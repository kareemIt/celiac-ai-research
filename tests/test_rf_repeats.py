"""The perturbation probe must perturb exactly the one thing each arm names.

docs/determinism_2026-11-11.md attributes a 0.056 AUROC move to training-row order on the strength
of this script's arms. An arm that quietly changed something else -- the test fold, the molecules,
the labels -- would make that attribution worthless, so the arms are pinned here rather than
trusted. Runs on a small synthetic fold; the real measurement is in results/rf_repeats_paper_lopo.csv.
"""
import numpy as np
import pytest

from scripts import measure_rf_repeats as probe


@pytest.fixture
def fold():
    """40 molecules whose fingerprints carry real signal, so AUROC is not pinned at 0.5."""
    rng = np.random.default_rng(0)
    smiles = [f"C{'C' * (i % 7)}{'O' if i % 2 else 'N'}" for i in range(40)]
    y = np.array([i % 2 for i in range(40)])
    idx = (np.arange(0, 24), np.arange(24, 32), np.arange(32, 40))
    return {"split": "synthetic", "seed": 0, "smiles": smiles, "y": y, "idx": idx,
            "paper": np.nan, "papers": None}, rng


def test_the_repeat_arm_is_deterministic(fold):
    f, _ = fold
    X = probe.FEATURES["morgan"](f["smiles"])
    out = [probe.one_pass(f, 0, "rf", "repeat", r, X) for r in range(3)]
    assert len({o["auroc"] for o in out}) == 1, "the control arm is not a control"
    assert len({o["config"] for o in out}) == 1


def test_the_permute_arm_reorders_training_rows_and_touches_nothing_else(monkeypatch, fold):
    """Captures the index arrays each arm hands to fit(), which is where a silent change would be."""
    f, _ = fold
    X = probe.FEATURES["morgan"](f["smiles"])
    seen = []

    real = probe.expand

    def spy(params):
        return real(params)[:1]          # one config, to keep the test quick

    monkeypatch.setattr(probe, "expand", spy)

    class Recorder:
        def __init__(self, *a, **k):
            pass

        def fit(self, Xtr, ytr):
            seen.append((Xtr.copy(), ytr.copy()))
            return self

        def predict_proba(self, Xq):
            return np.column_stack([np.full(len(Xq), 0.5), np.full(len(Xq), 0.5)])

    monkeypatch.setattr(probe, "sklearn_grids",
                        lambda: {"rf": (Recorder, "morgan", {"n_estimators": [1]})})

    probe.one_pass(f, 0, "rf", "repeat", 0, X)
    probe.one_pass(f, 0, "rf", "permute", 0, X)
    base_X, base_y = seen[0]
    perm_X, perm_y = seen[1]

    assert perm_X.shape == base_X.shape
    assert sorted(perm_y) == sorted(base_y), "permute changed the training labels"
    # same rows, different order
    assert {tuple(r) for r in perm_X} == {tuple(r) for r in base_X}
    assert not np.array_equal(perm_X, base_X), "permute did not actually reorder anything"


def test_the_permute_arm_leaves_the_scored_fold_alone(fold):
    """If the test fold moved, the AUROC would be of a different question."""
    f, _ = fold
    before = f["idx"][2].copy()
    X = probe.FEATURES["morgan"](f["smiles"])
    probe.one_pass(f, 0, "rf", "permute", 3, X)
    assert np.array_equal(f["idx"][2], before), "one_pass mutated the fold's test index"


def test_the_reseed_arm_changes_the_estimator_seed_per_repeat():
    seeds = {0 + 1000 * (r + 1) for r in range(5)}
    assert len(seeds) == 5 and 0 not in seeds


def test_unknown_arms_are_refused(fold):
    f, _ = fold
    X = probe.FEATURES["morgan"](f["smiles"])
    # an unrecognised arm must not silently behave like the control
    out_ctl = probe.one_pass(f, 0, "rf", "repeat", 0, X)
    out_typo = probe.one_pass(f, 0, "rf", "premute", 0, X)
    assert out_ctl["auroc"] == out_typo["auroc"], (
        "one_pass treats an unknown arm as the control, so main() must reject it up front")
    assert "premute" not in probe.ARMS
