"""The analysis logic added for the deterministic 20-seed arm.

Two things here could produce a confidently wrong result:

  * `_retarget` rebinds module globals in `analyse_valid_baseline_comparison` so its statistics can
    be reused on a different arm and seed range. If that broke the reused code, every number this
    script prints would be wrong in a way no eyeball would catch. `test_the_reuse_reproduces_the_committed_statistics`
    is the guard, and it runs against the real committed artifact.
  * `draw_delta` compares two training draws. If it silently aligned the wrong molecules, it would
    report nondeterminism that is really a join bug, so the alignment is asserted in the code and
    the assertion is tested here.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyse_det20_comparison as d20  # noqa: E402
import analyse_valid_baseline_comparison as avbc  # noqa: E402

RESULTS = ROOT / "results"
RNG = np.random.default_rng(0)


@pytest.fixture(autouse=True)
def _restore_globals():
    """`_retarget` mutates another module; leave it as it was so test order cannot matter."""
    saved = {k: getattr(avbc, k) for k in
             ("SEEDS", "BASELINES", "QWEN_ARMS", "MODELS", "FROZEN", "QWEN", "GATE_PAIRS")}
    yield
    for k, v in saved.items():
        setattr(avbc, k, v)


def test_the_reuse_reproduces_the_committed_statistics():
    # The one test that touches real data: if the reuse drifts from the committed 10-seed outputs,
    # nothing the new script reports can be trusted.
    d20.self_test()


def test_retarget_builds_the_four_cascade_designs():
    d20._retarget(range(20), ["qwen_det20"] + d20.BASELINES, "qwen_det20")
    assert avbc.GATE_PAIRS == [("qwen_det20", "rf"), ("qwen_det20", "xgb"),
                               ("rf", "qwen_det20"), ("xgb", "qwen_det20")]
    assert avbc.FROZEN == "qwen_det20", "paired deltas must be taken against the new arm"
    # Missing this one made the phase-1 pairing check look for the committed arm's label and report
    # zero pairable seeds; every global the reused code reads must be retargeted, not just FROZEN.
    assert avbc.QWEN == "qwen_det20", "the phase-1 pairing check reads QWEN"
    assert list(avbc.SEEDS) == list(range(20))


def _two_draws(n=12, seeds=range(10), shift=0.0, flip=0):
    """Two prediction sets on identical molecules and labels, differing only in probability."""
    rng = np.random.default_rng(3)
    old, new = [], []
    for seed in seeds:
        sm = [f"C{seed}_{i}" for i in range(n)]
        y = (rng.random(n) < 0.5).astype(int)
        pa = np.clip(0.5 + (y - 0.5) * rng.uniform(0.2, 0.9, n), 0.01, 0.99)
        pb = np.clip(pa + shift, 0.01, 0.99)
        for j in range(flip):           # force decision flips on the first `flip` molecules
            pb[j] = 1 - pa[j]
        old.append(pd.DataFrame({"seed": seed, "fold": "test", "smiles": sm, "y": y,
                                 "logodds": np.log(pa / (1 - pa))}))
        new.append(pd.DataFrame({"model": d20.ARM, "seed": seed, "smiles": sm, "y": y, "p": pb}))
    return pd.concat(old, ignore_index=True), pd.concat(new, ignore_index=True)


def test_identical_draws_report_no_difference(tmp_path, monkeypatch):
    old, new = _two_draws(shift=0.0)
    monkeypatch.setattr(d20, "RESULTS", tmp_path)
    old.to_csv(tmp_path / "jev_qlora_preds_tg2v2.csv", index=False)
    per_seed, summary = d20.draw_delta(new, RNG)
    assert (per_seed.decision_flips == 0).all()
    assert per_seed.mean_abs_dp.max() < 1e-9
    assert summary.d_abs_max.max() < 1e-9


def test_decision_flips_are_counted(tmp_path, monkeypatch):
    old, new = _two_draws(flip=3)
    monkeypatch.setattr(d20, "RESULTS", tmp_path)
    old.to_csv(tmp_path / "jev_qlora_preds_tg2v2.csv", index=False)
    per_seed, _ = d20.draw_delta(new, RNG)
    assert (per_seed.decision_flips == 3).all()
    assert np.allclose(per_seed.decision_flip_rate, 3 / 12)


def test_misaligned_molecules_are_refused(tmp_path, monkeypatch):
    # A join bug would masquerade as nondeterminism, so the alignment must raise rather than align.
    old, new = _two_draws()
    new = new.copy()
    new.loc[new.index[0], "smiles"] = "SOMETHING_ELSE"
    monkeypatch.setattr(d20, "RESULTS", tmp_path)
    old.to_csv(tmp_path / "jev_qlora_preds_tg2v2.csv", index=False)
    with pytest.raises(AssertionError, match="not on one fold"):
        d20.draw_delta(new, RNG)


def test_flipped_labels_are_refused(tmp_path, monkeypatch):
    old, new = _two_draws()
    new = new.copy()
    new.loc[new.index[0], "y"] = 1 - new.loc[new.index[0], "y"]
    monkeypatch.setattr(d20, "RESULTS", tmp_path)
    old.to_csv(tmp_path / "jev_qlora_preds_tg2v2.csv", index=False)
    with pytest.raises(AssertionError, match="labels differ"):
        d20.draw_delta(new, RNG)


def test_brier_direction_is_counted_as_an_improvement_when_it_falls(tmp_path, monkeypatch):
    # Lower Brier is better, so "new_better_seeds" must use the opposite sign to AUROC.
    old, new = _two_draws(shift=0.0)
    new = new.copy()
    # push every probability towards its own label, which can only lower Brier
    monkeypatch.setattr(d20, "RESULTS", tmp_path)
    old.to_csv(tmp_path / "jev_qlora_preds_tg2v2.csv", index=False)
    new["p"] = np.where(new.y == 1, np.minimum(new.p + 0.05, 0.99),
                        np.maximum(new.p - 0.05, 0.01))
    _, summary = d20.draw_delta(new, RNG)
    row = summary[summary.metric == "brier"].iloc[0]
    assert row.d_mean < 0, "Brier should have fallen"
    assert row.new_better_seeds == 10, "a fall in Brier must count as the new draw being better"
