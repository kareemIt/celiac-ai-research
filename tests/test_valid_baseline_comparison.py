"""The properties docs/qwen_validation_baseline_comparison_2026-11-17.md rests on.

The document's claims are of two kinds, and each has a way of being faked:

  * "nothing was chosen on test" -- faked by a gate threshold that sees a test label. Pinned by
    permuting the test labels and asserting every frozen cut is unchanged.
  * "the cascade routes rather than corrects" -- faked by a cascade accounting that silently drops
    one model's contribution. Pinned by the two end cases (full and minimal coverage) and by the
    identity that where two models never disagree the cascade error equals the fallback's exactly.

Phase-1 artifact verification is itself asserted inside `artifacts()`, so a test that the assertion
fires on corrupted input is what keeps that verification honest.

No committed result file is read for its contents except the validation predictions and the split
file, and nothing is written.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyse_qwen_errors import THRESHOLD  # noqa: E402
from analyse_selective_cascade import _cascade_rows, confidence, wrong  # noqa: E402
from analyse_valid_baseline_comparison import (  # noqa: E402
    BASELINES,
    MODELS,
    SEEDS,
    SPLIT,
    VALID_PREDS,
    artifacts,
    baseline_validation,
    cascades,
    overlap,
    per_seed_metrics,
    reliability,
    transfer,
)

RESULTS = ROOT / "results"
RNG = np.random.default_rng(0)


# --------------------------------------------------------------------------- synthetic fixtures

def synth(n=40, models=MODELS, seeds=SEEDS, shift=0.0, rng=None):
    """A valid-or-test frame with the columns the analysis needs, molecules shared across models."""
    rng = rng or np.random.default_rng(7)
    rows = []
    for seed in seeds:
        smiles = [f"C{seed}_{i}" for i in range(n)]
        y = (rng.random(n) < 0.5).astype(int)
        for j, model in enumerate(models):
            p = np.clip(0.5 + (y - 0.5) * rng.uniform(0.1, 0.9, n) + shift * j, 0.001, 0.999)
            rows.append(pd.DataFrame({"model": model, "seed": seed, "smiles": smiles,
                                      "y": y, "p": p}))
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------- phase 1

def test_the_committed_validation_file_passes_every_phase_one_check():
    # The one test that touches the real artifact: if it stops passing, no table in the document is
    # safe to read, so it must fail here rather than be rediscovered downstream.
    from analyse_valid_baseline_comparison import test_frame, validation_frame
    out = artifacts(validation_frame(), test_frame())
    assert out.ok.all()
    assert len(out) >= 15


def test_phase_one_checks_fail_on_a_flipped_label():
    valid = synth()
    bad = valid.copy()
    bad.loc[0, "y"] = 1 - bad.loc[0, "y"]
    with pytest.raises(AssertionError):
        artifacts(bad, synth())


def test_baseline_validation_keeps_only_the_scaffold_valid_rows_of_the_pairable_seeds():
    v = baseline_validation()
    raw = pd.read_csv(VALID_PREDS)
    assert set(v.model) == set(BASELINES)
    assert set(v.seed) == set(SEEDS)
    # Restricted to BASELINES: the file also holds the three-model ensemble's validation rows,
    # which this comparison deliberately does not pair against Qwen.
    assert len(v) == len(raw[(raw.split == SPLIT) & raw.seed.isin(list(SEEDS))
                             & raw.model.isin(BASELINES)])
    assert list(v.columns) == ["model", "seed", "smiles", "y", "p"]


# --------------------------------------------------------------------------- phase 2

def test_metrics_are_computed_per_seed_and_never_pooled_across_folds():
    f = synth()
    out = per_seed_metrics(f, "valid")
    assert len(out) == len(list(SEEDS)) * len(MODELS)
    assert (out.fold == "valid").all()
    assert set(out.n) == {40}


def test_reliability_bins_partition_every_prediction():
    f = synth()
    out = reliability({"valid": f})
    for model, g in out.groupby("model"):
        assert g.n.sum() == len(f[f.model == model])


# --------------------------------------------------------------------------- phases 3-4

def test_a_frozen_cut_does_not_depend_on_a_single_test_label():
    # The whole document rests on this: the cut comes from validation, so permuting every test
    # label must leave it untouched. Only the realized error may move.
    valid, test = synth(), synth()
    scrambled = test.copy()
    scrambled["y"] = RNG.permutation(scrambled.y.to_numpy())
    a, _, _ = transfer(valid, test, _aurc(valid, test), RNG)
    b, _, _ = transfer(valid, scrambled, _aurc(valid, scrambled), RNG)
    pd.testing.assert_series_equal(a.cut, b.cut)
    pd.testing.assert_series_equal(a.test_coverage, b.test_coverage)


def _aurc(valid, test):
    """The minimal aurc frame transfer() needs for its ordering-transfer correlation."""
    rows = [{"fold": f, "model": m, "seed": s, "aurc": 0.1 + 0.01 * s}
            for f in ("valid", "test") for m in MODELS for s in SEEDS]
    return pd.DataFrame(rows)


def test_realized_coverage_is_reported_not_targeted():
    valid, test = synth(), synth(rng=np.random.default_rng(99))
    per_seed, summary, _ = transfer(valid, test, _aurc(valid, test), RNG)
    assert (per_seed.valid_coverage > 0).all()
    # validation coverage must track the target; test coverage is free to miss it
    assert (summary.valid_coverage_mean - summary.target_coverage).abs().max() < 0.05
    assert "coverage_gap" in per_seed.columns


def test_coverage_is_monotone_in_the_target():
    valid, test = synth(), synth()
    per_seed, _, _ = transfer(valid, test, _aurc(valid, test), RNG)
    for (model, seed), g in per_seed.groupby(["model", "seed"]):
        g = g.sort_values("target_coverage")
        assert g.valid_coverage.is_monotonic_increasing
        assert g.cut.is_monotonic_decreasing


# --------------------------------------------------------------------------- phase 5 cascades

def _fold(y, pg, pf, gate="g", fb="f"):
    return {gate: pd.DataFrame({"y": y, "p": pg}), fb: pd.DataFrame({"y": y, "p": pf})}


def test_full_coverage_cascade_is_the_gate_and_zero_coverage_is_the_fallback():
    y = np.array([1, 0, 1, 0])
    fold = _fold(y, [0.9, 0.9, 0.9, 0.9], [0.1, 0.1, 0.1, 0.1])   # gate 2/4 wrong, fallback 2/4
    allin = _cascade_rows(fold, "g", "f", np.ones(4, bool), "x", 0)
    none = _cascade_rows(fold, "g", "f", np.zeros(4, bool), "x", 0)
    assert allin["cascade_error"] == allin["gate_alone_error"]
    assert none["cascade_error"] == none["fallback_alone_error"]


def test_a_cascade_cannot_change_an_outcome_where_the_models_agree():
    # The identity the conclusion is read off: identical decisions on the accepted molecules means
    # cascade error == fallback error exactly, whatever the coverage.
    y = np.array([1, 0, 1, 0, 1, 0])
    pg = np.array([0.95, 0.05, 0.60, 0.40, 0.51, 0.49])
    pf = np.array([0.80, 0.20, 0.70, 0.30, 0.52, 0.48])           # same side of 0.5 everywhere
    fold = _fold(y, pg, pf)
    assert ((pg >= THRESHOLD) == (pf >= THRESHOLD)).all()
    for cov in (0.0, 0.34, 0.67, 1.0):
        keep = confidence(pg) >= np.quantile(confidence(pg), 1 - cov) if cov else np.zeros(6, bool)
        r = _cascade_rows(fold, "g", "f", keep, "x", 0)
        assert r["cascade_error"] == pytest.approx(r["fallback_alone_error"])


def test_cascade_accounting_uses_the_gate_where_it_accepts():
    y = np.array([1, 1, 0, 0])
    fold = _fold(y, [0.9, 0.9, 0.9, 0.9], [0.1, 0.1, 0.1, 0.1])   # they disagree everywhere
    r = _cascade_rows(fold, "g", "f", np.array([True, True, False, False]), "x", 0)
    assert r["cascade_error"] == 0.0           # gate right on its two, fallback right on the rest
    assert r["coverage"] == 0.5


def test_cascades_reports_both_a_validated_and_an_oracle_row_for_every_design():
    valid, test = synth(), synth()
    per_seed, summary = cascades(valid, test, RNG)
    assert set(per_seed.design) == {"validated", "oracle_topk"}
    # four designs: two Qwen arms gating two baselines, and two baselines gating two Qwen arms
    assert per_seed.groupby("design").apply(
        lambda g: g.groupby(["gate", "fallback"]).ngroups, include_groups=False).eq(8).all()
    assert summary.d_vs_fallback_alone.notna().all()


def test_an_oracle_gate_is_never_reported_as_validated():
    valid, test = synth(), synth(rng=np.random.default_rng(5))
    per_seed, _ = cascades(valid, test, RNG)
    v = per_seed[per_seed.design == "validated"]
    o = per_seed[per_seed.design == "oracle_topk"]
    # the oracle cut hits its target coverage on test by construction; the validated one need not
    assert (o.coverage - o.target_coverage).abs().max() <= 1.0 / 40 + 1e-9
    assert (v.coverage - v.target_coverage).abs().max() > (o.coverage - o.target_coverage).abs().max()


# --------------------------------------------------------------------------- phase 6 overlap

def test_overlap_counts_corrections_in_both_directions():
    valid, test = synth(), synth()
    per_seed, summary = overlap(valid, test, RNG)
    assert len(summary) == 8
    for _, r in per_seed.iterrows():
        assert r.gate_corrects_fallback + r.fallback_corrects_gate <= r.disagreements_overall
        assert r.disagreements_on_accepted <= r.disagreements_overall
        assert r.accepted <= r.n


def test_shared_errors_cannot_exceed_either_models_errors():
    valid, test = synth(), synth()
    per_seed, _ = overlap(valid, test, RNG)
    for _, r in per_seed.iterrows():
        g = test[(test.model == r.gate) & (test.seed == r.seed)]
        f = test[(test.model == r.fallback) & (test.seed == r.seed)]
        assert r.shared_errors_overall <= min(wrong(g.y, g.p).sum(), wrong(f.y, f.p).sum())
