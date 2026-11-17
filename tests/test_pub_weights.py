"""The publication-balanced weighting is a prespecified intervention; its properties are pinned.

Every claim the design document makes about the weights is checked here, so a later edit to
src/training/pub_weights.py cannot quietly change what the experiment is.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training import pub_weights as pw


def test_balances_classes_within_each_publication():
    """The whole hypothesis: after weighting, a publication's active fraction carries no signal."""
    paper = ["A"] * 10 + ["B"] * 10
    y = [1] * 8 + [0] * 2 + [1] * 2 + [0] * 8      # A is 80% active, B is 20%
    w = pw.weights(paper, y)
    for p in ("A", "B"):
        m = np.array(paper) == p
        act = np.array(y)[m] == 1
        assert w[m][act].sum() == pytest.approx(w[m][~act].sum())


def test_publication_mass_is_preserved_not_equalised():
    """A 30-molecule paper must keep three times the gradient mass of a 10-molecule one."""
    paper = ["A"] * 30 + ["B"] * 10
    y = [1] * 20 + [0] * 10 + [1] * 5 + [0] * 5
    w = pw.weights(paper, y)
    a, b = np.array(paper) == "A", np.array(paper) == "B"
    assert w[a].sum() / w[b].sum() == pytest.approx(3.0)


def test_mean_weight_is_one():
    """Total gradient mass is unchanged, so the arms need no learning-rate adjustment."""
    rng = np.random.default_rng(0)
    paper = rng.choice(list("ABCDE"), 200)
    y = rng.integers(0, 2, 200)
    assert pw.weights(paper, y).mean() == pytest.approx(1.0)


def test_single_class_publication_is_left_alone():
    paper = ["A"] * 10 + ["B"] * 10
    y = [1] * 10 + [1] * 5 + [0] * 5
    w = pw.weights(paper, y)
    a = np.array(paper) == "A"
    assert np.allclose(w[a], w[a][0])              # uniform inside the single-class paper


def test_unattributable_molecules_are_uniform():
    """The 36% of molecules with no provenance are not a publication and are not balanced."""
    paper = [None] * 10 + ["A"] * 10
    y = [1] * 9 + [0] + [1] * 8 + [0] * 2
    w = pw.weights(paper, y)
    n = np.array([p is None for p in paper])
    assert np.allclose(w[n], w[n][0])


def test_small_publications_are_pooled_and_uniform():
    paper = ["A"] * 20 + ["x1", "x1", "x2"]        # x1, x2 are below MIN_STRATUM
    y = [1] * 10 + [0] * 10 + [1, 1, 0]
    w = pw.weights(paper, y)
    small = np.isin(np.array(paper, dtype=object), ["x1", "x2"])
    assert pw.MIN_STRATUM == 5
    assert np.allclose(w[small], w[small][0])


def test_cap_binds():
    """One molecule of a class in a large paper would otherwise take tens of times the gradient."""
    paper = ["A"] * 101
    y = [1] * 100 + [0]
    uncapped = pw.weights(paper, y, cap=np.inf)
    capped = pw.weights(paper, y, cap=5.0)
    # the cap is on the raw weight, before the mean-1 normalisation, so it bounds the heaviest
    # molecule's weight and not the max/min ratio -- the ratio falls from 100x to about 10x
    assert uncapped.max() / uncapped.min() == pytest.approx(100.0)
    assert capped.max() / capped.min() == pytest.approx(5.0 / (50.5 / 100))
    assert capped.max() < uncapped.max()


def test_matched_compute_control_has_the_identical_weight_multiset():
    """F must differ from E only in which molecule gets which weight."""
    rng = np.random.default_rng(1)
    paper = rng.choice(list("ABCD"), 120)
    y = rng.integers(0, 2, 120)
    e, f = pw.weights(paper, y), pw.permuted_weights(paper, y, seed=3)
    assert np.allclose(np.sort(e), np.sort(f))
    assert pw.kish(e) == pytest.approx(pw.kish(f))
    assert not np.allclose(e, f)                   # and it is actually permuted


def test_shuffled_publication_control_preserves_stratum_sizes():
    rng = np.random.default_rng(2)
    paper = rng.choice(list("ABCD"), 120)
    y = rng.integers(0, 2, 120)
    g = pw.shuffled_publication_weights(paper, y, seed=4)
    assert g.mean() == pytest.approx(1.0)
    # near-uniform, which is the documented prediction and the documented limit of this control
    assert g.std() < pw.weights(paper, y).std()


def test_controls_are_deterministic_given_the_seed():
    paper = ["A"] * 20 + ["B"] * 20
    y = [1] * 15 + [0] * 5 + [1] * 5 + [0] * 15
    for fn in (pw.permuted_weights, pw.shuffled_publication_weights):
        assert np.allclose(fn(paper, y, seed=7), fn(paper, y, seed=7))
        assert not np.allclose(fn(paper, y, seed=7), fn(paper, y, seed=8))


def test_kish_matches_the_closed_form_for_uniform_weights():
    assert pw.kish(np.ones(50)) == pytest.approx(50.0)
    assert pw.kish([2.0, 0.0]) == pytest.approx(1.0)
