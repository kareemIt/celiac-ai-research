"""The frozen epoch rule is a prespecification, so its behaviour is pinned rather than trusted.

If any of these fail, the rule changed after it was frozen, and every comparison selected with it
needs re-deriving. src/evaluation/epoch_rule.py documents the grounds for the freeze.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import epoch_rule


def test_frozen_identity():
    """The rule's name and the rule it supersedes are part of the prespecification."""
    assert epoch_rule.NAME == "valid_auroc"
    assert epoch_rule.SUPERSEDES == "valid_brier"
    assert epoch_rule.FROZEN_ON == "2026-11-17"


def test_auroc_matches_sklearn():
    """The local AUROC exists to keep the module import-light, not to be a different metric."""
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.integers(0, 2, 40)
        if y.min() == y.max():
            continue
        p = rng.random(40).round(2)          # rounding forces ties, which is where they differ
        assert epoch_rule.score(y, p) == pytest.approx(sk.roc_auc_score(y, p))


def test_constant_predictor_is_half():
    assert epoch_rule.score([0, 0, 1, 1], [0.3, 0.3, 0.3, 0.3]) == pytest.approx(0.5)


def test_single_class_fold_is_nan():
    assert np.isnan(epoch_rule.score([1, 1, 1], [0.1, 0.5, 0.9]))


def test_selects_highest_validation_auroc():
    y = [0, 0, 1, 1]
    ps = [[0.9, 0.8, 0.2, 0.1],          # epoch 1: perfectly inverted, AUROC 0
          [0.1, 0.2, 0.8, 0.9],          # epoch 2: perfect, AUROC 1
          [0.4, 0.6, 0.5, 0.5]]          # epoch 3: middling
    assert epoch_rule.select([1, 2, 3], [y] * 3, ps) == 2


def test_ties_go_to_the_earliest_epoch():
    y = [0, 1]
    ps = [[0.1, 0.9], [0.2, 0.8], [0.3, 0.7]]   # all perfect
    assert epoch_rule.select([1, 2, 3], [y] * 3, ps) == 1


def test_all_nan_falls_back_to_last_epoch():
    """A single-class validation fold leaves the rule no signal; an unguided run keeps the last."""
    y = [1, 1]
    assert epoch_rule.select([1, 2, 3], [y] * 3, [[0.1, 0.2]] * 3) == 3


def test_epoch_zero_is_rejected():
    """Epoch 0 is the untrained adapter. Letting a rule pick it would mean selecting no training."""
    with pytest.raises(ValueError):
        epoch_rule.select([0, 1], [[0, 1]] * 2, [[0.1, 0.9]] * 2)


def test_frozen_rule_applied_to_arm_a_reproduces_the_committed_file():
    """The re-derivation is the next experiment's baseline, so it must not drift silently."""
    pd = pytest.importorskip("pandas")
    path = ROOT / "results" / "frozen_epoch_rule.csv"
    if not path.exists():
        pytest.skip("run scripts/freeze_epoch_rule.py first")
    sys.path.insert(0, str(ROOT / "scripts"))
    import freeze_epoch_rule as fz
    if not fz.ARM_A.exists():
        pytest.skip("arm A per-epoch predictions not present")
    got = fz.apply_frozen(fz.load(fz.ARM_A))
    want = pd.read_csv(path)
    assert sorted(got.seed) == sorted(want.seed)
    pd.testing.assert_series_equal(got.set_index("seed").frozen_epoch.sort_index(),
                                   want.set_index("seed").frozen_epoch.sort_index())
    assert got.test_auroc.mean() == pytest.approx(want.test_auroc.mean(), abs=1e-9)
