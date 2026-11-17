"""The properties docs/qwen_full_precision_readout_2026-11-17.md rests on.

The document's conclusion -- that bf16 quantisation did not materially affect the model comparison --
is an upper-bound argument: a finer readout can only reorder molecules that currently tie, so the
AUROC under the most favourable tie resolution bounds what re-scoring could deliver. If the tie
accounting or the bound were wrong in the optimistic direction the conclusion would be unfounded, so
both are pinned, including the identity that ties them together.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_readout_precision import (  # noqa: E402
    auroc_bounds,
    dyadic_exponent,
    tie_blocks,
)

RESULTS = ROOT / "results"


def test_dyadic_exponent_finds_the_grid():
    assert dyadic_exponent(0.0) == 0
    assert dyadic_exponent(3.0) == 0
    assert dyadic_exponent(-0.5) == 1
    assert dyadic_exponent(0.03125) == 5          # 2**-5, the spacing Qwen's readout actually has
    assert dyadic_exponent(0.09375) == 5          # 3 * 2**-5
    assert dyadic_exponent(1.0 / 3.0) is None     # not a dyadic rational at all


def test_dyadic_exponent_separates_a_coarse_grid_from_an_ordinary_float():
    rng = np.random.default_rng(0)
    coarse = np.round(rng.random(200) * 64) / 32
    assert max(dyadic_exponent(v) for v in coarse) <= 5
    ordinary = rng.random(200)
    assert all((dyadic_exponent(v) or 99) > 12 for v in ordinary), \
        "a float64 draw must not look like a coarse grid"


def test_same_class_ties_cost_nothing():
    # Two actives sharing a score are never compared by AUROC, so they are not an unresolved pair.
    t = tie_blocks(p=[0.9, 0.9, 0.1], y=[1, 1, 0])
    assert t["tie_blocks"] == 1
    assert t["mixed_class_tie_blocks"] == 0
    assert t["unresolved_pairs"] == 0


def test_a_mixed_tie_is_counted_as_unresolved_pairs():
    t = tie_blocks(p=[0.5, 0.5, 0.5, 0.9], y=[1, 1, 0, 1])
    assert t["mixed_class_tie_blocks"] == 1
    assert t["molecules_in_mixed_ties"] == 3
    assert t["unresolved_pairs"] == 2             # two actives against one inactive
    assert t["distinct_scores"] == 2


def test_bounds_bracket_the_reported_auroc_and_collapse_without_ties():
    y = [0, 0, 1, 1]
    lo, mid, hi = auroc_bounds(y, [0.1, 0.2, 0.8, 0.9])
    assert (lo, mid, hi) == (1.0, 1.0, 1.0)
    lo, mid, hi = auroc_bounds(y, [0.5, 0.5, 0.5, 0.5])
    assert (lo, mid, hi) == (0.0, 0.5, 1.0)


def test_the_ambiguity_is_exactly_the_unresolved_pair_fraction():
    # This identity is what makes the bound tight rather than a guess: the width of the AUROC
    # interval is the share of (active, inactive) pairs the model left tied.
    rng = np.random.default_rng(1)
    for _ in range(5):
        y = rng.integers(0, 2, 40)
        if len(np.unique(y)) < 2:
            continue
        p = np.round(rng.random(40) * 8) / 8      # coarse, so there are mixed ties
        lo, mid, hi = auroc_bounds(y, p)
        t = tie_blocks(p, y)
        expected = t["unresolved_pairs"] / (y.sum() * (len(y) - y.sum()))
        np.testing.assert_allclose(hi - lo, expected, atol=1e-9)
        np.testing.assert_allclose(mid, (lo + hi) / 2, atol=1e-9)


def test_committed_bounds_are_monotone_in_the_scenario():
    f = pd.read_csv(RESULTS / "readout_precision_bounds.csv")
    order = {"reported": 0, "qwen_best": 1, "extreme": 2}
    for (arm, baseline), g in f.groupby(["arm", "baseline"]):
        g = g.assign(k=g.scenario.map(order)).sort_values("k")
        assert g.d_auroc.is_monotonic_increasing, (arm, baseline, g.d_auroc.tolist())


def test_committed_blocker_table_is_consistent():
    # The blocker is the whole reason the re-score was not run; if this drifts, the document is
    # describing a situation that no longer exists.
    f = pd.read_csv(RESULTS / "readout_precision_blocker.csv")
    assert len(f) == 10
    assert f.adapter_present.all()
    assert (f.rescorable == (f.saved_adapter_epoch_valid_brier
                             == f.required_epoch_valid_auroc)).all()
    assert int(f.rescorable.sum()) == 6


def test_qwen_scores_are_on_a_coarse_grid_and_the_baselines_are_not():
    f = pd.read_csv(RESULTS / "readout_precision_grid.csv")
    qwen = f[f.model.str.startswith("qwen")]
    base = f[~f.model.str.startswith("qwen")]
    assert (qwen.share_on_coarse_grid == 1.0).all()
    assert qwen.max_dyadic_exponent.max() <= 8
    # Not zero: a random forest's score is a vote fraction, so a few land on 1/2, 1/4 and the like
    # by arithmetic accident. The contrast with 100% is the point.
    assert base.share_on_coarse_grid.max() < 0.15
    # XGBoost's scores are dyadic too -- they are float32 -- but on a grid 2**-33 fine, which is
    # not a readout limit. "Coarse" (k <= 12) is the property that matters, and only Qwen has it.
    assert (qwen.finest_spacing >= 2.0 ** -8).all()
    assert (base.finest_spacing.dropna() < 2.0 ** -8).any()
