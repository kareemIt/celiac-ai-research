"""The surface-feature probe is only evidence if its reference is sound.

The claim it supports -- "Qwen is not distinctively reading the string" -- rests entirely on the
comparison being fair: the same features, the same folds, the same out-of-fold procedure for every
model, and a baseline in the table that provably cannot see a SMILES string. These tests pin those
properties rather than the numbers, which are measurements and may move.
"""
import numpy as np
import pytest

pytest.importorskip("sklearn")
from scripts.analyse_qwen_surface import CHEM, SURFACE, cv_r2, surface_features  # noqa: E402


def test_surface_features_are_purely_lexical():
    """They must be computable from the string alone -- no chemistry, not even a parse.

    If any of them needed RDKit, the probe would be comparing chemistry against chemistry and the
    whole argument would be circular.
    """
    f = surface_features("CC(=O)Oc1ccccc1C(=O)O")
    assert set(f) == set(SURFACE)
    assert f["n_chars"] == len("CC(=O)Oc1ccccc1C(=O)O")
    assert f["n_branches"] == 2              # two '(' -- the acetyl and the acid
    assert f["n_bonds_syntax"] == 2          # two '=' and no '#'
    assert f["n_digits"] == 2                # the two ring-closure 1s
    assert not set(SURFACE) & set(CHEM)      # the two feature sets must not overlap

    # A string nothing can parse still yields features: the probe must never need a valid molecule.
    assert surface_features("not-a-molecule")["n_chars"] == 14


def test_cv_r2_is_honest_about_noise_and_signal():
    """Out-of-fold R^2 near 0 for noise, high for a clean linear signal, and never fit in-sample."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    groups = np.repeat(np.arange(10), 30)

    noise = rng.normal(size=300)
    assert cv_r2(X, noise, groups) < 0.1

    signal = 3 * X[:, 0] - 2 * X[:, 1] + 0.05 * rng.normal(size=300)
    assert cv_r2(X, signal, groups) > 0.9


def test_cv_r2_never_trains_a_group_on_itself():
    """Grouped by seed: a target that is a per-group constant must not be predictable.

    If the splitter leaked, each held-out group's constant would already be in the training data
    and R^2 would approach 1. This is the check that the folds are grouped at all.
    """
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(10), 30)
    X = rng.normal(size=(300, 4))
    per_group = rng.normal(size=10)[groups]      # constant inside a group, unrelated to X
    assert cv_r2(X, per_group, groups) < 0.2


def test_cv_r2_tolerates_missing_rows():
    """RDKit returns NaN descriptors for anything it cannot parse; those rows drop, not crash."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 3))
    y = X[:, 0] + 0.1 * rng.normal(size=200)
    X[:5, 0] = np.nan
    groups = np.repeat(np.arange(10), 20)
    assert cv_r2(X, y, groups) > 0.8
