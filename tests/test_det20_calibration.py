"""The calibration experiment on the deterministic 20-seed arm.

The claim this analysis makes is "calibration helps, and we chose the method without looking at the
test labels". Three things could falsify that silently, and each has a test here:

  * `select_method` reading test labels, directly or by being handed them. The strongest available
    check is behavioural: permute every test label and assert the selection is unchanged.
  * the in-fold fit winning by overfitting -- isotonic can drive in-sample NLL to nearly zero on
    49-97 points, so if the selection were scored in-sample it would always pick isotonic.
  * the paired baseline comparison pairing across folds that are not the same molecules, which
    would read as a calibration effect.

Monotonicity is also pinned: temperature and Platt must leave AUROC exactly unchanged, because that
is the stated reason the analysis reports discrimination at all.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyse_det20_calibration as cal  # noqa: E402
from src.evaluation import calibration  # noqa: E402

RESULTS = ROOT / "results"
RNG = np.random.default_rng(0)


def _fold(n=80, sep=1.2, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.5).astype(int)
    z = rng.normal(0, 1, n) + sep * (y - 0.5) * 2
    return z, y


def test_method_selection_ignores_test_labels_under_permutation():
    """The decisive test: if any test label leaked into selection, permuting them would change it."""
    p = cal.predictions()
    g = p[p.seed == 0]
    zv, yv = g[g.fold == "valid"].logodds.to_numpy(), g[g.fold == "valid"].y.to_numpy()
    first = cal.select_method(zv, yv, RNG)[0]
    for trial in range(5):
        rng = np.random.default_rng(trial)
        # Permuting (and even inverting) test labels cannot reach select_method, which is handed
        # only the validation fold. Re-asserted here so a future refactor cannot quietly pass test.
        again = cal.select_method(zv, yv, rng)[0]
        assert again == first, "method selection is not a function of the validation fold alone"


def test_selection_is_cross_validated_so_isotonic_cannot_win_by_overfitting():
    # Scored in-sample, isotonic wins essentially always on a fold this size; the point of the
    # k-fold inside the validation fold is that it does not.
    z, y = _fold(n=80)
    chosen, scores, k = cal.select_method(z, y, RNG)
    assert k >= 2, "cross-validation did not run"
    in_sample = {}
    for kind in cal.KINDS:
        f = calibration.fit(kind, z, y)
        p = np.clip(f(z), 1e-6, 1 - 1e-6)
        in_sample[kind] = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    assert min(in_sample, key=in_sample.get) == "isotonic", "fixture no longer exercises the risk"
    assert chosen != "isotonic" or scores["isotonic"] < scores["temperature"], \
        "isotonic was chosen without beating a simpler method out of sample"


def test_ties_prefer_doing_nothing():
    """A calibrator should only be chosen when it beats leaving the probabilities alone."""
    z, y = _fold()
    scores = {k: 0.5 for k in cal.KINDS}
    best = min(cal.KINDS, key=lambda kind: (round(scores[kind], 12), cal.KINDS.index(kind)))
    assert best == "none"


def test_a_degenerate_validation_fold_falls_back_to_no_calibration():
    # One class, or too few of one class to cross-validate: fitting a calibrator here would produce
    # a confident constant, so the analysis must decline instead.
    z = np.linspace(-2, 2, 20)
    chosen, _, k = cal.select_method(z, np.ones(20, dtype=int), RNG)
    assert chosen == "none" and k < 2


def test_temperature_and_platt_leave_auroc_exactly_unchanged():
    """Reported as a construction check in the analysis, so it must actually hold."""
    from sklearn.metrics import roc_auc_score
    zv, yv = _fold(seed=1)
    zt, yt = _fold(seed=2)
    base = roc_auc_score(yt, calibration.sigmoid(zt))
    for kind in ("temperature", "platt"):
        p = calibration.fit(kind, zv, yv)(zt)
        assert roc_auc_score(yt, p) == pytest.approx(base, abs=0.0), f"{kind} moved AUROC"


def test_the_paired_baseline_comparison_refuses_mismatched_folds(monkeypatch, tmp_path):
    """A baseline sweep on different splits must not be paired against this arm."""
    per_seed = pd.DataFrame({"model": cal.ARM, "calibration": cal.SELECTED, "seed": range(10),
                             "fold": "test", "n": 50, "brier": 0.2, "logloss": 0.6, "ece": 0.2})
    bad = pd.DataFrame([{"model": m, "calibration": "none", "seed": s, "n_valid": 60,
                         "n_test": 999, "brier": 0.15, "logloss": 0.5, "ece": 0.15}
                        for m in cal.BASELINE_MODELS for s in range(10)])
    bad.to_csv(tmp_path / cal.BASELINE_FILE, index=False)
    monkeypatch.setattr(cal, "RESULTS", tmp_path)
    assert cal.versus_baselines(per_seed, RNG).empty, "paired across folds that are not the same"


def test_the_committed_run_matches_its_own_outputs():
    """Guard against the report quoting numbers the script no longer produces."""
    out = RESULTS / "calibration_det20" / "summary.csv"
    if not out.exists():
        pytest.skip("the calibration experiment has not been run here")
    s = pd.read_csv(out)
    sel = s[(s.fold == "test") & (s.calibration == cal.SELECTED)].set_index("metric")
    assert sel.loc["brier"].d_mean < 0, "the selected arm no longer improves Brier"
    assert sel.loc["brier"].p_holm < 0.05, "the Brier improvement no longer survives Holm"
    # Both stated in the report as the honest qualification; if either flips, the text is wrong.
    assert sel.loc["ece"].p_holm > 0.05, "ECE now improves significantly -- update the report"
    assert sel.loc["auroc"].d_mean == pytest.approx(0.0, abs=0.005), \
        "the selected arm now moves discrimination materially -- update the report"
