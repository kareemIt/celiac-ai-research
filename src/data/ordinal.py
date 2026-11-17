"""Ordered potency levels for the TG2 set, derived from pIC50 without editing any stored label.

docs/qwen_diagnostic_2026-11-16.md Phase 3 arm B trains a Jev decision over K ordered potency
levels instead of the binary IC50 <= 1 uM label. This module is the only place the levels are
defined, so arms B, C and D cannot drift apart.

Two properties the experiment depends on, both enforced here rather than assumed:

1. **The arms train on the same molecules.** 57 of the 720 molecules have no measured pIC50: they
   are the confirmed negatives `tg2.classification` admits from a censored ">X uM" bound, and all
   carry label 0. Dropping them would make arm B's training set 663 molecules against arm A's 720
   -- 7.9% fewer, all of one class -- so the comparison would confound the objective with the data.
   They are placed in the bottom level instead, and `censored_bounds` proves that placement is
   implied by the bound rather than imputed: a ">X uM" record puts an *upper* bound of
   6 - log10(X) on the molecule's pIC50, so if that ceiling is below the first bin edge the
   molecule provably belongs in bin 0. `levels()` raises if any censored molecule fails that test.

2. **Bin edges are fit on training molecules only.** Quantile edges computed over the whole set
   would leak the test fold's potency distribution into the training target.

The level is an *ordered* quantity. A plain K-way cross-entropy would treat the levels as unrelated
names, which is the thing the experiment is trying to improve on; `soft_targets` is what makes the
loss ordering-aware. See scripts/run_jev_ordinal.py.
"""
import numpy as np
import pandas as pd

from src.data import chembl, tg2

K = 5                 # ordered potency levels; the Jev Score rubric allows 2-10
BOTTOM = 0            # index of the least-potent level
CUT = 6.0             # pIC50 of the project's 1 uM binary threshold, as tg2.classification uses it
LOW_LEVELS = 2        # of the K levels, how many sit below CUT (the set is ~47% inactive)


def pic50(blank_qualifier="exact"):
    """Median pIC50 per molecule, for the molecules that have an exact IC50 at all."""
    return tg2.combined("regression", blank_qualifier=blank_qualifier).set_index("smiles").y


def censored_bounds():
    """Upper bound on pIC50 for each molecule whose only IC50 record is a '>X uM' bound.

    A '>X uM' IC50 means the true IC50 exceeds X, so pIC50 = 6 - log10(IC50 in uM) is *below*
    6 - log10(X). Both sources are consulted because tg2.combined unions them and each stores the
    qualifier in its own column.
    """
    out = {}
    raw_p = tg2.load_raw()
    cens = raw_p[(raw_p["Type"] == "IC50") & (raw_p["Acqual"] == ">") & raw_p["Value"].gt(0)]
    for s, v in cens.groupby("smiles")["Value"].max().items():
        out[s] = 6 - np.log10(v)                      # uM, as tg2.regression reads it

    raw_c = chembl.load_raw()
    rel = raw_c["standard_relation"].astype("string")
    cc = raw_c[(raw_c["standard_type"] == "IC50") & rel.str.contains(">", na=False)
               & raw_c["standard_value"].gt(0)]
    for s, v in cc.groupby("smiles")["standard_value"].max().items():
        out.setdefault(s, 6 - np.log10(v / 1000.0))   # ChEMBL stores nM
    return pd.Series(out, dtype=float, name="pic50_ceiling")


def edges(train_pic50, k=K, cut=CUT):
    """Interior bin edges (k - 1 of them), fit on training molecules, **anchored at the threshold**.

    Plain quantile edges are wrong here and the first version of this function had that bug. The
    40th-percentile edge lands near pIC50 6.0 but not on it, so a level straddles the 1 uM boundary
    and holds molecules of both binary classes. Thresholding the ordinal readout then cannot
    reproduce the binary label: measured over the ten scaffold seeds, agreement was 0.92-1.00. Arm B
    would carry a structural handicap on the binary endpoint that arm A does not, and a null result
    would be uninterpretable.

    So one interior edge is pinned to `cut` and the rest are quantiles *within* each side. Every
    level then lies wholly above or wholly below the threshold, the levels are a strict refinement
    of the binary label, and agreement is 1.000 on every seed by construction.
    """
    v = np.asarray(train_pic50, float)
    lo, hi = v[v < cut], v[v >= cut]
    if len(lo) < LOW_LEVELS or len(hi) < k - LOW_LEVELS:
        raise ValueError(f"training fold has {len(lo)} molecules below and {len(hi)} above pIC50 "
                         f"{cut}; need {LOW_LEVELS} and {k - LOW_LEVELS}")
    # LOW_LEVELS levels below the cut and k - LOW_LEVELS above it, each side split at its own
    # quantiles, with `cut` itself as the middle edge.
    below = np.quantile(lo, np.linspace(0, 1, LOW_LEVELS + 1)[1:-1])
    above = np.quantile(hi, np.linspace(0, 1, k - LOW_LEVELS + 1)[1:-1])
    return np.concatenate([below, [cut], above])


def levels(smiles, train_smiles, k=K, blank_qualifier="exact"):
    """Ordered level in 0..k-1 for every molecule in `smiles`, with edges fit on `train_smiles`.

    Molecules with a measured pIC50 are binned. Molecules without one are placed in the bottom
    level, and that is *checked*: their censored bound must put their pIC50 ceiling below the first
    interior edge. A molecule with neither a value nor a usable bound is a data defect, not
    something to guess at, so it raises.
    """
    p = pic50(blank_qualifier)
    train_vals = p.reindex(pd.Index(train_smiles)).dropna()
    if len(train_vals) < k:
        raise ValueError(f"only {len(train_vals)} training molecules have a pIC50; need >= {k}")
    e = edges(train_vals, k)

    ceil = censored_bounds()
    out, placed = {}, []
    for s in smiles:
        if s in p.index and np.isfinite(p[s]):
            out[s] = int(np.searchsorted(e, p[s], side="right"))
        else:
            c = ceil.get(s, np.nan)
            if not np.isfinite(c):
                raise ValueError(f"{s!r} has neither a pIC50 nor a censored bound")
            if c >= e[0]:
                raise ValueError(
                    f"{s!r} has a censored pIC50 ceiling of {c:.2f}, which is not below the first "
                    f"bin edge {e[0]:.2f}; placing it in the bottom level would assume a potency "
                    f"the data does not support")
            out[s] = BOTTOM
            placed.append(s)
    return pd.Series(out, dtype=int, name="level").reindex(smiles), e, placed


def soft_targets(level, k=K, tau=1.0):
    """Distance-decayed target distribution over the k levels: the ordering-aware part of the loss.

    A K-way cross-entropy on a one-hot target treats "level 1 when the answer is 2" and "level 5
    when the answer is 2" as equally wrong, which throws away exactly the ordering this experiment
    is about. The target here puts mass exp(-|j - level| / tau) on level j, so a near miss is
    scored as a near miss. tau -> 0 recovers the one-hot (ordering-blind) target, which is what
    makes `tau` the knob the shuffled-level control is run against.

    Returns a [len(level), k] array whose rows sum to 1.
    """
    lv = np.asarray(level, int)[:, None]
    w = np.exp(-np.abs(np.arange(k)[None, :] - lv) / float(tau))
    return w / w.sum(1, keepdims=True)


def binary_score(prob):
    """P(potent) from a [n, k] level distribution: the mass at or above the threshold.

    Because `edges` pins an interior edge at CUT, level >= LOW_LEVELS is exactly "pIC50 >= 6", i.e.
    the project's binary label. This is how arm B is scored on the untouched binary endpoint -- the
    stored label `y` is never re-derived from the levels.
    """
    return np.asarray(prob, float)[:, LOW_LEVELS:].sum(1)


def expected_level(prob):
    """Jev's Score readout: the probability-weighted level of a [n, k] distribution."""
    prob = np.asarray(prob, float)
    return prob @ np.arange(prob.shape[1])
