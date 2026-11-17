"""The primary endpoint's defining property: it must not reward a model that has no skill.

docs/proposal_publication_balance_2026-11-17.md section 4 rests entirely on within-publication AUROC
being blind to the between-publication class prior. If that stops being true the experiment measures
something else, so it is asserted here as a test rather than as prose.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from power_publication_endpoint import within_publication_auroc  # noqa: E402


def frame(paper, y, p):
    return pd.DataFrame({"paper": paper, "y": y, "p": p})


def test_prior_only_predictor_scores_chance_within_publications():
    """A predictor that outputs each publication's own active fraction and nothing else.

    Globally it looks skilled, because the publications really do differ in hit rate. Within
    publications it is constant, so it must score exactly 0.5 -- the whole argument for the endpoint.
    """
    paper = ["A"] * 10 + ["B"] * 10
    y = [1] * 8 + [0] * 2 + [1] * 2 + [0] * 8
    prior = {"A": 0.8, "B": 0.2}
    weighted, _, pubs, _, _ = within_publication_auroc(frame(paper, y, [prior[q] for q in paper]), 1)
    assert pubs == 2
    assert weighted == pytest.approx(0.5)


def test_degenerate_constant_predictor_also_scores_chance():
    paper = ["A"] * 10 + ["B"] * 10
    y = [1] * 8 + [0] * 2 + [1] * 2 + [0] * 8
    weighted, _, _, _, _ = within_publication_auroc(frame(paper, y, [0.5] * 20), 1)
    assert weighted == pytest.approx(0.5)


def test_perfect_within_publication_ranking_scores_one():
    paper = ["A"] * 6 + ["B"] * 6
    y = [1, 1, 1, 0, 0, 0] * 2
    p = [0.9, 0.8, 0.7, 0.3, 0.2, 0.1] * 2
    weighted, _, _, _, _ = within_publication_auroc(frame(paper, y, p), 1)
    assert weighted == pytest.approx(1.0)


def test_pairs_weighting_favours_the_bigger_publication():
    """A 3x3 publication must not count as much as a 10x10 one; the unweighted mean is reported
    beside the weighted one precisely so the difference stays visible."""
    paper = ["big"] * 20 + ["small"] * 6
    y = [1] * 10 + [0] * 10 + [1] * 3 + [0] * 3
    p = ([0.9] * 10 + [0.1] * 10) + ([0.1] * 3 + [0.9] * 3)   # big perfect, small inverted
    weighted, unweighted, _, pairs, _ = within_publication_auroc(frame(paper, y, p), 1)
    assert pairs == 100 + 9
    assert unweighted == pytest.approx(0.5)
    assert weighted == pytest.approx(100 / 109)


def test_min_class_excludes_publications_without_both_classes():
    paper = ["A"] * 6 + ["B"] * 6
    y = [1, 1, 1, 0, 0, 0] + [1] * 6         # B is single-class
    p = [0.9, 0.8, 0.7, 0.3, 0.2, 0.1] + [0.5] * 6
    _, _, pubs, _, _ = within_publication_auroc(frame(paper, y, p), 1)
    assert pubs == 1


def test_no_qualifying_publication_is_nan_not_zero():
    """A silently-zero endpoint would read as a catastrophic result instead of a missing one."""
    weighted, _, pubs, pairs, per = within_publication_auroc(frame(["A"] * 4, [1] * 4, [0.5] * 4), 1)
    assert np.isnan(weighted) and pubs == 0 and pairs == 0 and per == []
