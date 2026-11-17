"""The Phase 1 Qwen diagnostic is a paired comparison, so it is only valid if the Qwen run and the
state-of-the-art run scored the same molecules. That is an empirical property of two committed
files, not something the analysis can assume, so it is pinned here.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyse_qwen_errors import QWEN, SEEDS, holm, load_predictions, paired_vs_qwen  # noqa: E402

RESULTS = ROOT / "results"


def test_qwen_and_sota_share_the_scaffold_test_folds():
    """Seeds 0-9 of the `scaffold` protocol must hold identical test molecules in both files."""
    q = pd.read_csv(RESULTS / "jev_qlora_preds_tg2v2.csv")
    q = q[(q.fold == "test") & q.seed.isin(SEEDS)]
    s = pd.read_csv(RESULTS / "sota_preds_tg2v2.csv")
    s = s[(s.split == "scaffold") & s.seed.isin(SEEDS)]
    for seed in SEEDS:
        a = set(q[q.seed == seed].smiles)
        assert a, f"seed {seed} missing from the Qwen predictions"
        for model, g in s[s.seed == seed].groupby("model"):
            assert set(g.smiles) == a, f"{model} seed {seed} is scored on different molecules"


def test_load_predictions_covers_every_model_and_seed():
    preds = load_predictions()          # also runs the loader's own fold-identity assertions
    assert QWEN in set(preds.model)
    assert preds.model.nunique() == 11
    assert set(preds.seed) == set(SEEDS)
    assert preds.p.between(0, 1).all()


def test_holm_matches_the_textbook_step_down():
    """Conclusions now turn on this function, so it is pinned against hand-computed values.
    With m = 10 tests, the smallest p is multiplied by 10, the next by 9, and the sequence is
    forced non-decreasing."""
    p = [0.002, 0.037, 0.084, 0.105, 0.164, 0.275, 0.557, 0.625, 0.922, 0.922]
    got = holm(p)
    assert got[0] == pytest.approx(0.020)          # 0.002 * 10
    assert got[1] == pytest.approx(0.333)          # 0.037 * 9
    assert got[2] == pytest.approx(0.672)          # 0.084 * 8
    assert np.all(np.diff(got) >= -1e-12), "Holm output must be non-decreasing in p"
    assert np.all(got <= 1.0)


def test_holm_is_order_independent_and_passes_nan_through():
    p = np.array([0.04, np.nan, 0.001, 0.5])
    a = holm(p)
    perm = [3, 0, 2, 1]
    b = holm(p[perm])
    assert np.isnan(a[1]) and np.isnan(b[3])
    assert np.allclose(a[perm], b, equal_nan=True)
    # a NaN must not count toward the family size: three live tests here, so the smallest is x3
    assert a[2] == pytest.approx(0.003)


def test_holm_single_test_is_unadjusted():
    assert holm([0.031])[0] == pytest.approx(0.031)


def test_paired_vs_qwen_signs_follow_higher_is_better():
    """A baseline that beats Qwen on every seed must come out negative when high is good and
    positive when low is good -- the sign convention every table in the report is read with."""
    long = pd.DataFrame({"model": [QWEN] * 3 + ["other"] * 3, "bucket": ["a"] * 6,
                         "seed": [0, 1, 2] * 2, "value": [0.1, 0.2, 0.3, 0.6, 0.7, 0.8]})
    rng = np.random.default_rng(0)
    hi = paired_vs_qwen(long, ["bucket"], rng, higher_is_better=True)
    lo = paired_vs_qwen(long, ["bucket"], rng, higher_is_better=False)
    assert hi[hi.model == "other"].d_qwen_minus.iloc[0] == pytest.approx(-0.5)
    assert lo[lo.model == "other"].d_qwen_minus.iloc[0] == pytest.approx(0.5)
