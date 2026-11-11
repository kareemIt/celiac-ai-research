"""The Wichka & Lai reproduction: their label rules, their corrected base estimator, their metrics.

These guard the three things that would silently invalidate the reproduction: a label rule drifting
away from theirs, the corrected `CustomMLPClassifier` ceasing to work as an AdaBoost base estimator,
and the reproduction's own committed numbers moving without anyone noticing.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from reproduce_wichka import (ADA_KW, MLP_KW, THEIR_DROPS, CustomMLPClassifier,  # noqa: E402
                             their_labels, their_model)

RAW = ROOT / "data" / "raw" / "tg2" / "TG2_compound_smiles.csv"
MATRIX = ROOT / "data" / "raw" / "tg2" / "clf_celiac_desc_fing_data.csv"


def test_published_hyperparameters_are_the_ones_in_their_notebook():
    """Transcribed from notebook cell 45. A typo here invalidates everything downstream, and the
    learning rate in particular is quoted to 18 digits in their source."""
    assert MLP_KW == {"hidden_layer_sizes": (50,), "activation": "relu",
                      "learning_rate_init": 0.001, "max_iter": 1000}
    assert ADA_KW == {"n_estimators": 279, "learning_rate": 0.022977463078217686,
                      "random_state": 42}


def test_the_corrected_base_estimator_actually_boosts():
    """Correction 1 (CustomMLPClassifier for the undefined MLP_Base_For_AdaBoost) and correction 2
    (the _fit signature) are only right if AdaBoost can fit a real ensemble with them. Their class
    exists to consume sample_weight, which is exactly what AdaBoost requires of a base estimator."""
    from sklearn.utils.validation import has_fit_parameter
    assert has_fit_parameter(CustomMLPClassifier(), "sample_weight")

    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 8))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    model = their_model().set_params(n_estimators=3).fit(X, y)
    assert len(model.estimators_) == 3
    assert all(isinstance(e, CustomMLPClassifier) for e in model.estimators_)
    assert model.predict_proba(X).shape == (60, 2)


def test_their_label_rules_recover_their_published_class_counts():
    """216 active / 45 inactive / 75 unspecified, totalling the 336 molecules of their matrix. This
    is the strongest available check that the label reconstruction is theirs and not ours."""
    if not RAW.exists():
        pytest.skip("their TG2_compound_smiles.csv is not present")
    built, counts = their_labels(pd.read_csv(RAW))
    assert counts == {"active": 216, "inactive": 45, "unspecified": 75, "non_ic50_negatives": 44}
    assert len(built) == 336
    assert int(built.y.sum()) == 216


def test_the_unspecified_negatives_carry_measured_values_not_missing_ones():
    """Phase 3 turns on this: their 'unspecified' compounds are not molecules without evidence,
    they are molecules with a measured value between 10 and 301 whose PubChem outcome field is
    blank. Anything that silently admitted a missing value would change what the class means."""
    if not RAW.exists():
        pytest.skip("their TG2_compound_smiles.csv is not present")
    built, _ = their_labels(pd.read_csv(RAW))
    unspec = built[built.Activity == "Unspecified"]
    assert len(unspec) == 75
    assert unspec.Value.notna().all()
    assert unspec.Value.between(10, 301, inclusive="neither").all()
    # Their inactive branch applies no value filter at all, so it may hold missing values.
    assert (built.Activity == "Inactive").sum() == 45


def test_their_features_py_drop_list_disagrees_with_their_training_matrix():
    """A finding, pinned as a test so it cannot quietly stop being true: 21 of the 55 bits their
    deployed features.py drops are not the bits their training matrix dropped, because their
    notebook mixes column labels with positions when it builds the list."""
    if not MATRIX.exists():
        pytest.skip("their feature matrix is not present")
    header_bits = {int(c) for c in pd.read_csv(MATRIX, nrows=0).columns[:-1] if c.isdigit()}
    features_py_bits = set(range(512)) - set(THEIR_DROPS)
    assert len(header_bits) == len(features_py_bits) == 457
    assert len(features_py_bits - header_bits) == 21


def test_the_committed_reproduction_still_says_what_phase_1_reports():
    path = ROOT / "results" / "wichka_reproduction.csv"
    if not path.exists():
        pytest.skip("run scripts/reproduce_wichka.py first")
    d = pd.read_csv(path).set_index("evaluation")
    hold = d.loc["their 75:25 holdout"]
    assert hold.n == 84                                  # 25% of 336
    assert hold.tp + hold.fn + hold.fp + hold.tn == 84   # confusion matrix closes
    assert 0.85 < hold.accuracy < 1.0
    # Their CV scored AUC on hard labels, which is the mean of sensitivity and specificity, not an
    # AUROC. The two must not be allowed to drift into being reported as the same thing.
    assert hold.auroc_on_labels == pytest.approx((hold.sensitivity + hold.specificity) / 2)
    assert hold.auroc != pytest.approx(hold.auroc_on_labels, abs=1e-6)


def test_the_feature_rebuild_still_matches_their_matrix():
    path = ROOT / "results" / "wichka_features.csv"
    if not path.exists():
        pytest.skip("run scripts/reproduce_wichka.py --section rebuild first")
    d = pd.read_csv(path).set_index("check")
    assert d.loc["our rebuild rows", "value"] == 336
    assert d.loc["our rebuild columns", "value"] == 667
    assert d.loc["paired fingerprint cells identical", "value"] == 1.0
    assert d.loc["paired labels identical", "value"] == 1.0
    # 207 of 210 descriptors reproduce exactly; the three that do not are RDKit definition changes.
    assert d.loc["descriptor columns reproducing on every paired row", "value"] >= 207


def test_label_policy_summary_reports_both_policies_failing_differently():
    """The comparison is only useful if it is two-sided. Our stricter policy is better on the
    molecules their rules admitted without an IC50, and worse on the ones whose potency value has a
    blank qualifier -- where we discard the value and then label the molecule from a censored bound
    in the same record. Both directions must survive in the committed summary."""
    path = ROOT / "results" / "label_policy_summary.csv"
    if not path.exists():
        pytest.skip("run scripts/compare_label_policy.py first")
    s = pd.read_csv(path).set_index("quantity").value
    assert s["their class: active"] == 216 and s["their class: inactive"] == 45
    # against them: negatives admitted on a Ki, with no value, or as a censored bound
    assert s["their negatives selected on a Ki value"] == 36
    assert s["their negatives with no value at all"] == 19
    assert s["their negatives that are censored '>' bounds"] == 31
    # against us: potency values discarded for a blank qualifier, then labelled from a bound
    assert s["IC50 rows with a value and a blank qualifier"] > s["IC50 rows qualified '>'"]
    assert s["of those, we call inactive although that median IC50 <= 1 uM"] >= 1


def test_disagreements_are_all_explained_rather_than_left_as_a_count():
    path = ROOT / "results" / "label_policy_disagreements.csv"
    if not path.exists():
        pytest.skip("run scripts/compare_label_policy.py first")
    d = pd.read_csv(path)
    assert len(d) > 0
    assert not d.reason.str.startswith("unexplained").any()
    assert not (d.reason == "excluded by us for another reason").any()
    assert not (d.reason == "agree").any()          # agreements are not written to this file
    # Every disagreement is one of the three shapes: they say active and we say inactive, they say
    # inactive and we say active, or we exclude the molecule. Anything else is a bug in the join.
    assert set(d.our_label.unique()) <= {"0", "1", "excluded", 0, 1}


def test_fold_contained_selection_uses_only_the_training_fold():
    """The leakage control Phase 2 rests on. `select` must decide which bits to keep from the rows
    it is given and nothing else, so a column that is constant in the training fold is dropped even
    when the held-out rows vary on it -- that is the whole point of containing the selection."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_wichka_phase2 import select

    rng = np.random.default_rng(0)
    fp = rng.integers(0, 2, (60, 12)).astype(float)
    fp[:40, 3] = 1.0          # constant in the training fold, varying outside it
    fp[40:, 3] = rng.integers(0, 2, 20)
    fp[:, 7] = fp[:, 6]       # perfectly correlated pair: one of them must go

    kept_train, n_train = select(fp[:40], fp)
    kept_all, n_all = select(fp, fp)
    assert kept_train.shape == (60, n_train)
    assert n_train < n_all          # the fold-blind selection keeps the column the fold cannot see
    # and the correlated duplicate is removed either way
    assert n_all <= fp.shape[1] - 1


def test_selection_refuses_to_continue_when_almost_nothing_survives():
    """The design's own failure criterion: too few bits is a result to report, not a run to fudge."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_wichka_phase2 import select

    flat = np.ones((30, 20))
    flat[:, 0] = np.arange(30)      # one informative column, the rest constant
    with pytest.raises(SystemExit):
        select(flat, flat)


def test_phase2_arm_c_compares_both_models_on_identical_test_molecules():
    """The comparison is only a comparison if the folds are shared. Our random forest is scored
    from its committed predictions, so a mismatch in fold coverage would silently compare different
    molecules -- this asserts every arm C fold has a paired random-forest row."""
    t = ROOT / "results" / "wichka_phase2_armC.csv"
    r = ROOT / "results" / "wichka_phase2_rf.csv"
    if not (t.exists() and r.exists()):
        pytest.skip("run scripts/run_wichka_phase2.py first")
    theirs, rf = pd.read_csv(t), pd.read_csv(r)
    key = ["split", "seed"]
    assert len(theirs) == len(theirs.drop_duplicates(key))
    assert set(map(tuple, theirs[key].values)) == set(map(tuple, rf[key].values))
    merged = theirs.merge(rf, on=key, suffixes=("_t", "_rf"))
    # Same test molecules means the same count and the same positives in the ground truth.
    assert (merged.n_test_t == merged.n_test_rf).all()
    assert (merged.tp_t + merged.fn_t == merged.tp_rf + merged.fn_rf).all()


def test_phase2_paired_result_still_says_what_the_write_up_says():
    path = ROOT / "results" / "wichka_phase2_paired.csv"
    if not path.exists():
        pytest.skip("run scripts/run_wichka_phase2.py --arm summarise first")
    d = pd.read_csv(path).set_index("split")
    # Our random forest wins on both scaffold arms, with intervals excluding zero.
    for split in ("scaffold", "scaffold_pub"):
        assert d.loc[split, "auroc_delta"] < 0
        assert d.loc[split, "auroc_delta_hi"] < 0
    # Under publication shift the two are indistinguishable: the interval must straddle zero.
    assert d.loc["paper_lopo", "auroc_delta_lo"] < 0 < d.loc["paper_lopo", "auroc_delta_hi"]
    # And the sensitivity difference there is not established either, however large it looks.
    assert d.loc["paper_lopo", "sensitivity_delta"] > 0
    assert d.loc["paper_lopo", "sensitivity_delta_lo"] < 0


def test_phase2_arm_b_shows_their_global_selection_was_immaterial():
    path = ROOT / "results" / "wichka_phase2_armB.csv"
    if not path.exists():
        pytest.skip("run scripts/run_wichka_phase2.py --arm B first")
    b = pd.read_csv(path)
    w = b.pivot(index="seed", columns="selection", values="auroc")
    assert set(w.columns) == {"contained", "global"}
    delta = (w["contained"] - w["global"]).dropna()
    # Fold-contained selection is not worse than their leaky global selection, and the difference
    # is well inside fold-to-fold noise. If this ever fails, the leakage mattered after all.
    assert abs(delta.mean()) < delta.std()


def test_phase3_negative_tagging_matches_their_published_class_counts():
    """The provenance tagging must partition exactly their 120 negatives and 216 actives, merged to
    327 parents. A tag that silently dropped molecules would make every Phase 3 rate wrong."""
    path = ROOT / "results" / "wichka_phase3_negatives.csv"
    if not path.exists():
        pytest.skip("run scripts/run_wichka_phase3.py first")
    d = pd.read_csv(path)
    assert len(d) == 327
    assert int((d.y == 1).sum()) == 212          # 216 rows merge to 212 parent structures
    counts = d[d.y == 0].provenance.value_counts().to_dict()
    assert set(counts) == {"exact IC50", "censored lower bound",
                           "Ki against an IC50 threshold", "no value at all"}
    assert sum(counts.values()) == 115           # 120 negative rows, merged to parents


def test_phase3_unspecified_compounds_all_carry_a_measured_value():
    """Phase 3's central factual claim, and the one that corrected our own write-up twice: the
    compounds their label field leaves blank are the ones WITH measurements. If this ever fails,
    the claim that they are sound negatives at a 0.6 uM threshold fails with it."""
    sys.path.insert(0, str(ROOT / "scripts"))
    if not RAW.exists():
        pytest.skip("their TG2_compound_smiles.csv is not present")
    built, _ = their_labels(pd.read_csv(RAW))
    unspec = built[built.Activity == "Unspecified"]
    inactive = built[built.Activity == "Inactive"]
    assert unspec.Value.notna().all()                  # all 75 have a value
    assert int(inactive.Value.isna().sum()) == 19       # and 19 "inactives" have none
    assert unspec.Value.min() > 10                      # every value is well above the active cut


def test_phase3_errors_run_opposite_to_evidence_quality():
    """Direction-consistent, not significant -- so this asserts the ordering and NOT a gap. It also
    asserts the intervals overlap, because a test that let the claim harden into significance would
    be worse than no test."""
    path = ROOT / "results" / "wichka_phase3_provenance.csv"
    if not path.exists():
        pytest.skip("run scripts/run_wichka_phase3.py first")
    d = pd.read_csv(path).set_index("negatives")
    exact, ki = d.loc["exact IC50"], d.loc["Ki against an IC50 threshold"]
    assert exact.auroc < ki.auroc                       # weak evidence is the easier negative
    assert exact.specificity < ki.specificity
    assert exact.specificity_hi > ki.specificity_lo     # and the difference is not established


def test_phase4_independence_check_rejects_stereoisomers_of_training_molecules():
    """The 233-molecule candidate set failed on exactly this: their fingerprints are stereo-blind,
    so a stereoisomer of a training molecule is the same input vector, not a similar one. A test
    that only compared SMILES would have passed the bad set."""
    path = ROOT / "results" / "pretrained_independence.csv"
    if not path.exists():
        pytest.skip("run scripts/check_pretrained_independence.py first")
    d = pd.read_csv(path)
    assert len(d) == 631
    # Nothing in their training set may be called independent, and nor may a near-duplicate.
    assert not d.loc[d.in_their_training_set, "independent"].any()
    assert not d.loc[d.max_tanimoto_to_training >= 0.99, "independent"].any()
    assert not d.loc[d.shares_skeleton, "independent"].any()
    # The candidate set we first nominated was about half contaminated.
    cand = d[~d.in_their_export]
    assert len(cand) == 233
    assert int(cand.shares_skeleton.sum()) > 100
    # And the usable set is bigger than that candidate set, not smaller.
    assert int(d.independent.sum()) > len(cand)


def test_phase4_independent_set_is_not_a_novel_chemistry_test():
    """Guards the caveat, not the result: most of the independent molecules sit on scaffolds their
    training set already contains, so this set tests unseen molecules and not unseen chemistry."""
    path = ROOT / "results" / "pretrained_independence.csv"
    if not path.exists():
        pytest.skip("run scripts/check_pretrained_independence.py first")
    d = pd.read_csv(path)
    ind = d[d.independent]
    assert ind.shares_scaffold.mean() > 0.5
    assert ind.y.mean() < 0.3          # and it is far more inactive-skewed than their own data


def test_pretrained_model_is_a_34_estimator_samme_r_ensemble():
    """Read from the live object inside the sandbox. Two things matter: the algorithm is SAMME.R,
    which is why it cannot be loaded on current scikit-learn, and only 34 of its 279 advertised
    estimators were ever fitted."""
    path = ROOT / "results" / "pretrained_model_report.csv"
    if not path.exists():
        pytest.skip("run scripts/run_pretrained_sandbox.sh first")
    r = pd.read_csv(path, index_col=0).value
    assert r["algorithm"] == "SAMME.R"
    assert r["base_estimator"] == "CustomMLPClassifier"
    assert int(r["n_estimators_param"]) == 279
    assert int(r["estimators_fitted"]) == 34
    assert int(r["n_features_in"]) == 667
    assert int(r["bits_features_py_gets_wrong"]) == 21


def test_pretrained_model_ranks_better_than_chance_but_does_not_filter():
    """Both halves are the finding: real signal on unseen molecules, and uselessness at its own
    threshold on data whose prevalence differs from its training set."""
    path = ROOT / "results" / "pretrained_evaluation.csv"
    if not path.exists():
        pytest.skip("run scripts/analyse_pretrained.py first")
    d = pd.read_csv(path).set_index("features")
    t = d.loc["training_cols"]
    assert t.n == 299 and t.n_active == 60
    assert t.auroc > 0.6                       # ranks better than chance
    assert t.pr_auc > t.n_active / t.n         # and better than the prevalence baseline
    assert t.specificity < 0.4                 # but calls most of the set active
    assert t.fp > 2 * t.tp
    # The features.py bug is real but small: it must not be allowed to read as catastrophic.
    gap = t.auroc - d.loc["features_py_cols"].auroc
    assert 0 < gap < 0.05
