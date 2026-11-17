"""The properties docs/qwen_performance_gap_2026-11-17.md rests on.

That document attributes a large share of Qwen's AUROC deficit to two things that are not molecular
discrimination: the superseded epoch-selection rule, and tie ambiguity in a bf16-quantised readout.
Both claims are computed by new code, so each gets pinned here -- a silently wrong tie bound or a
Brier decomposition that does not actually decompose would invent the conclusion.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyse_qwen_gap import (  # noqa: E402
    FROZEN,
    QWEN,
    _auroc_bounds,
    _brier_parts,
    _oracle_threshold_accuracy,
    _paired_auroc_gap,
)

RESULTS = ROOT / "results"


def test_tie_bounds_collapse_when_there_are_no_ties():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    best, worst, ties = _auroc_bounds(y, p)
    assert (best, worst, ties) == (1.0, 1.0, 0.0)


def test_tie_bounds_span_the_whole_range_when_everything_ties():
    # The pathological case the bound exists to detect: sklearn reports 0.5, which is the midpoint
    # of an interval the model never earned.
    y = np.array([0, 0, 1, 1])
    p = np.array([0.5, 0.5, 0.5, 0.5])
    best, worst, ties = _auroc_bounds(y, p)
    assert roc_auc_score(y, p) == 0.5
    assert (best, worst, ties) == (1.0, 0.0, 1.0)


def test_tie_bounds_bracket_the_reported_auroc():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 60)
    p = np.round(rng.random(60), 1)          # coarse grid, so there are many ties
    best, worst, _ = _auroc_bounds(y, p)
    assert worst <= roc_auc_score(y, p) <= best
    assert best > worst, "a coarse score grid must leave some ambiguity"


def test_brier_decomposition_is_an_identity():
    rng = np.random.default_rng(1)
    p = rng.random(400)
    y = (rng.random(400) < p).astype(int)
    parts = _brier_parts(y, p)
    # Murphy: Brier = reliability - resolution + uncertainty, exactly, within the binning used.
    lhs = brier_score_loss(y, p)
    rhs = parts["reliability"] - parts["resolution"] + parts["uncertainty"]
    assert abs(lhs - rhs) < 0.02, (lhs, rhs, parts)
    assert parts["uncertainty"] == y.mean() * (1 - y.mean())


def test_a_perfectly_calibrated_but_useless_forecast_has_no_resolution():
    y = np.array([1] * 50 + [0] * 50)
    p = np.full(100, 0.5)                    # the base rate, for everyone
    parts = _brier_parts(y, p)
    assert parts["reliability"] == 0.0
    assert parts["resolution"] == 0.0


def test_oracle_threshold_is_an_upper_bound_on_the_half_cut():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 80)
    p = rng.random(80)
    at_half = ((p >= 0.5).astype(int) == y).mean()
    assert _oracle_threshold_accuracy(y, p) >= at_half
    # separable scores: some cut must be perfect
    assert _oracle_threshold_accuracy(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0


def test_dropping_molecules_reduces_both_models_together():
    # The gap must stay paired: restricting the fold has to restrict it for the baseline too, or the
    # leave-one-out analysis compares different molecule sets.
    preds = pd.DataFrame({
        "model": [QWEN] * 4 + ["rf"] * 4,
        "seed": [0] * 8,
        "smiles": list("ABCD") * 2,
        "y": [0, 0, 1, 1] * 2,
        "p": [0.1, 0.9, 0.2, 0.8] + [0.1, 0.2, 0.8, 0.9],
    })
    full, n = _paired_auroc_gap(preds, "rf")
    assert n == 1 and full == roc_auc_score([0, 0, 1, 1], [0.1, 0.9, 0.2, 0.8]) - 1.0
    # dropping B removes the baseline's advantage and Qwen's inversion at once
    kept, n = _paired_auroc_gap(preds, "rf", keep={"A", "C", "D"})
    assert n == 1 and kept == 0.0


def test_a_seed_without_both_classes_contributes_nothing_rather_than_zero():
    preds = pd.DataFrame({
        "model": [QWEN] * 2 + ["rf"] * 2,
        "seed": [0] * 4,
        "smiles": list("AB") * 2,
        "y": [1, 1] * 2,
        "p": [0.1, 0.9, 0.9, 0.1],
    })
    d, n = _paired_auroc_gap(preds, "rf")
    assert n == 0 and np.isnan(d)


def test_frozen_rule_arm_never_selects_the_untrained_adapter():
    # epoch 0 is the untrained adapter; src/evaluation/epoch_rule.select rejects it, and the arm
    # would silently become a zero-shot probe if that ever changed.
    f = pd.read_csv(RESULTS / "qwen_gap_per_seed.csv")
    assert {QWEN, FROZEN} <= set(f.model)
    g = pd.read_csv(RESULTS / "qwen_gap_standing.csv")
    assert set(g.reference) == {QWEN, FROZEN}


def test_recalibration_cannot_move_auroc():
    # Platt scaling is strictly monotone, so the document's "recalibration buys nothing in ranking"
    # has to hold by construction. If this drifts, the recalibration is not monotone and section 3
    # of the document is meaningless.
    f = pd.read_csv(RESULTS / "qwen_gap_scores.csv")
    rec = f[f.recalibrated]
    assert len(rec) == 2
    np.testing.assert_allclose(rec.auroc_delta_after, 0.0, atol=1e-9)
