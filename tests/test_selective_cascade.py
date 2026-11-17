"""The properties docs/qwen_selective_cascade_2026-11-17.md rests on.

The document's conclusion is an identity, not a statistical claim: on the molecules Qwen accepts at
20% coverage it and the baselines produce the same classifications, so the cascade cannot change any
prediction. Two things would fake that result -- a cascade accounting that silently drops the gate's
contribution, and a gate threshold that peeks at test labels -- so both are pinned, along with the
committed disagreement count the conclusion is read off.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyse_selective_cascade import (  # noqa: E402
    _cascade_rows,
    confidence,
    selective_error,
    validation_gate,
    wrong,
)

RESULTS = ROOT / "results"


def frame(y, p):
    return pd.DataFrame({"y": y, "p": p})


def test_confidence_is_distance_from_the_threshold():
    np.testing.assert_allclose(confidence([0.5, 0.9, 0.1, 1.0]), [0.0, 0.4, 0.4, 0.5])


def test_confidence_agrees_with_the_other_two_definitions():
    # For two classes, |p - 0.5|, max(p, 1-p) and |logit| are all monotone in each other, so the
    # document's claim that "which confidence definition" has one answer here is checkable.
    from scipy import stats
    p = np.array([0.02, 0.11, 0.29, 0.43, 0.52, 0.68, 0.81, 0.97])   # no symmetric pairs, no ties
    c = confidence(p)
    assert len(np.unique(c)) == len(c)
    for other in (np.maximum(p, 1 - p), np.abs(np.log(p / (1 - p)))):
        assert stats.spearmanr(c, other).statistic == 1.0


def test_selective_error_keeps_the_most_confident_fraction():
    rng = np.random.default_rng(0)
    y = [1, 1, 0, 0]
    p = [0.99, 0.6, 0.4, 0.01]          # only the second is near the cut, and all are correct
    err, sd, k = selective_error(y, p, 0.5, rng, draws=5)
    assert (err, sd, k) == (0.0, 0.0, 2)


def test_selective_error_on_a_fully_tied_score_is_the_overall_error():
    # With every molecule equally confident, no subset is better than the whole fold, whatever the
    # tie-break draws. This is the degenerate case the averaging exists for.
    rng = np.random.default_rng(0)
    y = np.array([1, 1, 0, 0, 1, 0, 1, 0, 1, 0])
    p = np.full(10, 0.7)                 # all predicted active, all equally confident
    err, _, k = selective_error(y, p, 0.4, rng, draws=400)
    assert k == 4
    np.testing.assert_allclose(err, wrong(y, p).mean(), atol=0.03)


def test_the_validation_gate_never_sees_test_data():
    # The cut is a function of the validation frame alone; the signature cannot take test labels and
    # the value must not change when a different test fold is scored with it.
    va = pd.DataFrame({"seed": [0] * 10, "p": np.linspace(0.5, 1.0, 10)})
    cut = validation_gate(va, 0.2)
    assert set(cut) == {0}
    again = validation_gate(va, 0.2)
    assert cut == again
    # 20% of 10 molecules is the 2 most confident, so the cut sits at the second-highest confidence
    c = np.sort(confidence(va.p.to_numpy()))[::-1]
    assert cut[0] == c[1]


def test_cascade_degenerates_to_each_model_at_the_extremes():
    test = {"gate": frame([1, 1, 0, 0], [0.9, 0.9, 0.1, 0.9]),
            "fb": frame([1, 1, 0, 0], [0.9, 0.1, 0.1, 0.1])}
    none = _cascade_rows(test, "gate", "fb", np.zeros(4, bool), "x", 0)
    assert none["cascade_error"] == none["fallback_alone_error"] == 0.25
    allk = _cascade_rows(test, "gate", "fb", np.ones(4, bool), "x", 0)
    assert allk["cascade_error"] == allk["gate_alone_error"] == 0.25


def test_a_cascade_cannot_change_anything_where_the_models_agree():
    # The document's central identity. Two models with identical decisions on the accepted set give
    # a cascade error exactly equal to the fallback alone, for any gate at all.
    y = [1, 1, 0, 0, 1, 0]
    gp = [0.95, 0.9, 0.05, 0.1, 0.4, 0.6]      # differs from fb only off the accepted set
    fp = [0.80, 0.7, 0.20, 0.3, 0.6, 0.4]
    test = {"gate": frame(y, gp), "fb": frame(y, fp)}
    accepted = np.array([True, True, True, True, False, False])
    assert (np.array(gp)[accepted] >= 0.5).tolist() == (np.array(fp)[accepted] >= 0.5).tolist()
    r = _cascade_rows(test, "gate", "fb", accepted, "x", 0)
    assert r["cascade_error"] == r["fallback_alone_error"]
    assert r["gate_error_on_accepted"] == r["fallback_error_on_accepted"]


def test_committed_reproduction_matches_the_phase_1_table():
    f = pd.read_csv(RESULTS / "cascade_reproduction.csv")
    # not exact: the committed value averaged 200 random tie-breaks from a different RNG stream, so
    # the residual is Monte Carlo noise in the tie-breaking, not a different statistic
    assert f.abs_diff.max() < 1e-3
    q = f[(f.model == "qwen_qlora") & np.isclose(f.coverage, 0.2)]
    np.testing.assert_allclose(q.selective_error, 0.0214, atol=1e-3)


def test_committed_overlap_shows_no_disagreement_on_the_accepted_set():
    # If this ever becomes nonzero the cascade stops being a no-op and the document's conclusion
    # has to be rewritten rather than merely re-measured.
    f = pd.read_csv(RESULTS / "cascade_overlap_per_seed.csv")
    assert len(f) == 40
    assert (f.decision_disagreements_on_accepted == 0).all()
    # They do disagree, just never inside the accepted set -- one (gate, fallback, seed) cell has no
    # disagreement anywhere, so this is asserted over the whole table rather than per cell.
    assert f.decision_disagreements_overall.sum() > 100, \
        "the models must disagree somewhere, or the folds are not what we think"
