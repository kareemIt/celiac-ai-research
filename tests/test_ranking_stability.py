"""The two pieces of logic in the stability sweep that are not just plumbing.

`perturbed` defines what each arm actually varies, and `cluster_bootstrap` is what keeps the
intervals honest about dependence between molecules in one publication. Both are cheap to check
without any fitted result, so they are checked here rather than inferred from the sweep's output.
The cases at the bottom are different: they pin the measured result the docs report, so a re-run that
changes the conclusion fails here instead of silently disagreeing with the write-up.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.analyse_ranking_stability import (cluster_bootstrap, decompose, first_place,
                                                pair_spread)
from scripts.run_ranking_stability import perturbed


def fold():
    return {"split": "paper_lopo", "seed": 3, "smiles": list("abcdefghij"),
            "y": np.array([0, 1] * 5), "idx": (np.arange(6), np.arange(6, 8), np.arange(8, 10)),
            "paper": "CHEMBL1", "papers": None}


def test_the_seed_arm_varies_only_the_estimator_seed():
    f, est = perturbed(fold(), "seed", 7)
    assert est == 7
    for got, want in zip(f["idx"], fold()["idx"]):
        assert list(got) == list(want)


def test_the_order_arm_permutes_training_rows_only_and_holds_the_seed():
    f, est = perturbed(fold(), "order", 0)
    tr, va, te = f["idx"]
    assert est == 0, "the order arm must not also move the estimator seed"
    assert sorted(tr) == list(range(6)), "a permutation, not a resample: same rows, new order"
    assert list(tr) != list(range(6)), "rep 0 of the order arm must actually permute"
    assert list(va) == [6, 7] and list(te) == [8, 9], "valid and test must not move"


def test_the_order_arm_is_reproducible_and_different_per_replicate():
    a, _ = perturbed(fold(), "order", 0)
    b, _ = perturbed(fold(), "order", 0)
    c, _ = perturbed(fold(), "order", 1)
    assert list(a["idx"][0]) == list(b["idx"][0])
    assert list(a["idx"][0]) != list(c["idx"][0])


def test_perturbing_does_not_mutate_the_fold_it_was_given():
    f = fold()
    perturbed(f, "order", 0)
    assert list(f["idx"][0]) == list(range(6))


def test_the_cluster_bootstrap_widens_when_the_clusters_are_what_differ():
    """Two publications disagreeing about the sign is the case a molecule-level bootstrap hides:
    resampling whole publications must produce an interval that spans both of them.
    """
    diff = np.array([0.2] * 20 + [-0.2] * 20)
    by_publication = np.array(["A"] * 20 + ["B"] * 20)
    lo, hi = cluster_bootstrap(diff, by_publication, 2000, np.random.default_rng(0))
    assert lo < -0.15 and hi > 0.15, "the interval must reach both publications' answers"
    per_molecule = np.arange(40).astype(str)
    lo2, hi2 = cluster_bootstrap(diff, per_molecule, 2000, np.random.default_rng(0))
    assert (hi2 - lo2) < (hi - lo), "the molecule-level interval is the one that understates"


def test_the_cluster_bootstrap_is_tight_when_every_cluster_agrees():
    diff = np.full(40, 0.1)
    lo, hi = cluster_bootstrap(diff, np.repeat(list("ABCD"), 10), 500, np.random.default_rng(0))
    assert lo == pytest.approx(0.1) and hi == pytest.approx(0.1)


def test_the_cluster_bootstrap_is_seeded():
    diff = np.random.default_rng(1).normal(size=30)
    cl = np.repeat(list("ABC"), 10)
    a = cluster_bootstrap(diff, cl, 500, np.random.default_rng(0))
    b = cluster_bootstrap(diff, cl, 500, np.random.default_rng(0))
    assert a == b


SUMMARY = Path(__file__).resolve().parents[1] / "results" / "ranking_stability_summary_tg2.csv"
summary = pytest.mark.skipif(not SUMMARY.exists(), reason="the sweep has not been run here")


@pytest.fixture(scope="module")
def measured():
    return pd.read_csv(SUMMARY)


@summary
def test_the_sweep_is_the_full_scope_it_was_costed_at():
    """1,860 fits: 10 replicates x 2 arms x 3 models x (20 scaffold + 11 paper_lopo) folds."""
    fits = pd.read_csv(SUMMARY.with_name("ranking_stability_tg2.csv"))
    assert len(fits) == 1860
    assert set(fits.arm) == {"seed", "order"} and set(fits.rep) == set(range(10))
    assert len(fits.groupby(["arm", "rep", "model", "split"])) == 120


@summary
def test_logistic_regression_is_flat_in_every_cell(measured):
    """The control. lbfgs on a fixed design matrix sees neither perturbation, so any movement here
    would mean the harness itself is the thing being measured.
    """
    control = measured[(measured.section == "floor") & (measured.model == "logreg")]
    assert len(control) == 4, "two protocols x two arms"
    assert (control["sd"] == 0.0).all() and (control["range"] == 0.0).all()


@summary
def test_the_floors_are_not_one_number(measured):
    """Pins §7.1: the 0.0744 is not a threshold, and no pooled tolerance covers both models."""
    floors = measured[measured.section == "floor"].set_index(["split", "model", "arm"])["range"]
    assert floors["paper_lopo", "rf", "order"] > floors["paper_lopo", "rf", "seed"]
    assert floors["paper_lopo", "xgb", "seed"] > floors["paper_lopo", "xgb", "order"], (
        "the arms disagree about which perturbation is worse, per model")
    lopo = floors.loc["paper_lopo"].drop("logreg", level=0)
    scaf = floors.loc["scaffold"].drop("logreg", level=0)
    assert lopo.min() > scaf.max() * 2, "paper_lopo floors must be the looser family"


@summary
def test_nothing_is_resolvable_on_either_protocol(measured):
    """Pins §7.3, the headline: all six pairs fail both criteria."""
    pairs = measured[measured.section == "resolvable"]
    assert len(pairs) == 6
    assert not pairs.resolvable.any()
    assert pairs.crosses_zero.all(), "every clustered interval must cross zero"
    assert (pairs.mean_diff.abs() < pairs.floor).all(), "every gap must be under its own floor"


@summary
def test_the_top_model_changes_on_paper_lopo_but_not_scaffold(measured):
    """Pins §7.2: a perturbation of no scientific content reorders the best of three baselines."""
    rank = measured[measured.section == "ranking"].set_index(["split", "arm"])
    assert rank.loc[("paper_lopo", "seed"), "top_model_changes"]
    assert rank.loc[("paper_lopo", "order"), "top_model_changes"]
    assert not rank.loc[("scaffold", "seed"), "top_model_changes"]
    assert not rank.loc[("scaffold", "order"), "top_model_changes"]
    assert rank.loc[("scaffold", "order"), "distinct_orders"] == 1


# ---------------------------------------------------------------- the follow-up analysis


def _means(rows):
    """A per-replicate mean frame of the shape per_rep_mean returns."""
    return pd.DataFrame(rows, columns=["split", "arm", "rep", "model", "auroc"])


def test_first_place_counts_the_winner_of_each_replicate():
    m = _means([("s", "seed", r, "a", 0.9 if r < 7 else 0.1) for r in range(10)]
               + [("s", "seed", r, "b", 0.5) for r in range(10)])
    got = first_place(m).set_index("model").first_share
    assert got["a"] == pytest.approx(0.7) and got["b"] == pytest.approx(0.3)


def test_pair_spread_flags_a_sign_change_and_not_a_merely_wide_one():
    flip = _means([("s", "seed", r, "a", 0.6) for r in range(4)]
                  + [("s", "seed", r, "b", 0.5 if r < 2 else 0.7) for r in range(4)])
    wide = _means([("s", "seed", r, "a", 0.9) for r in range(4)]
                  + [("s", "seed", r, "b", 0.1 if r < 2 else 0.5) for r in range(4)])
    assert pair_spread(flip).iloc[0].sign_flips, "a - b changes sign, so it must be flagged"
    r = pair_spread(wide).iloc[0]
    assert not r.sign_flips and r.spread == pytest.approx(0.4), "wide but one-signed is not a flip"


def test_the_variance_decomposition_separates_the_two_sources():
    """A fold that never moves but disagrees with the other folds is pure sampling error, and a
    fold that moves while all folds share a mean is pure algorithmic instability."""
    sampling = pd.DataFrame([{"split": "s", "model": "m", "arm": "seed", "seed": f, "rep": r,
                              "auroc": 0.5 + 0.1 * f} for f in range(4) for r in range(5)])
    algo = pd.DataFrame([{"split": "s", "model": "m", "arm": "seed", "seed": f, "rep": r,
                          "auroc": 0.5 + 0.1 * r} for f in range(4) for r in range(5)])
    a = decompose(sampling).iloc[0]
    b = decompose(algo).iloc[0]
    assert a.sd_within_fold == pytest.approx(0) and a.sd_between_folds > 0.1
    assert b.sd_within_fold > 0.1 and b.sd_between_folds == pytest.approx(0)
    assert a.share_algorithmic == pytest.approx(0) and b.share_algorithmic == pytest.approx(1)


def test_the_sampling_error_does_not_shrink_with_more_replicates():
    """The point of section 8.3: replication cannot buy precision the design does not have."""
    def se(n_reps):
        d = pd.DataFrame([{"split": "s", "model": "m", "arm": "seed", "seed": f, "rep": r,
                           "auroc": 0.5 + 0.1 * f} for f in range(4) for r in range(n_reps)])
        return decompose(d).iloc[0].se_sampling
    assert se(2) == pytest.approx(se(50)), "se_sampling must not depend on the replicate count"


@summary
def test_pooling_the_folds_is_what_narrows_the_interval(measured):
    """Pins section 8.4: the naive unit manufactures significance the clustered one does not find."""
    u = measured[measured.section == "unit"]
    assert len(u) == 6
    assert (u.pooled_width < u.cluster_width).sum() >= 4, "pooling must narrow most intervals"
    naive_sig = ((u.pooled_lo > 0) | (u.pooled_hi < 0)).sum()
    clustered_sig = ((u.cluster_lo > 0) | (u.cluster_hi < 0)).sum()
    assert clustered_sig == 0 and naive_sig >= 4, (
        f"the defensible analysis finds {clustered_sig} significant and the naive one {naive_sig}")
    within = (u.cluster_width / u.molecule_width)
    assert 0.8 < within.mean() < 1.3, "resampling molecules within folds must barely matter"


@summary
def test_tuning_selects_nearly_the_whole_grid_for_the_random_forest(measured):
    """Pins section 8.5, the second amplifier."""
    fits = pd.read_csv(SUMMARY.with_name("ranking_stability_tg2.csv"))
    rf = fits[(fits.model == "rf") & (fits.split == "scaffold")]
    assert rf.config.nunique() == 12, "the forest's grid is 12 wide and tuning uses all of it"
    assert rf.config.value_counts().iloc[0] / len(rf) < 0.3, "no configuration dominates"


@summary
def test_the_only_missing_aurocs_are_the_one_single_class_fold():
    """Pins section 8.1. AUROC is undefined on a fold whose test set holds one label, and exactly
    one fold is like that: paper_lopo fold 8 (CHEMBL4219231, 10 molecules). If a future run drops
    an AUROC anywhere else, that is a defect rather than a property of the data.
    """
    from scripts.verify_ranking_stability import single_class_folds
    d = pd.read_csv(SUMMARY.with_name("ranking_stability_tg2.csv"))
    p = pd.read_csv(SUMMARY.with_name("ranking_stability_preds_tg2.csv"))
    assert single_class_folds(p) == {("paper_lopo", 8)}
    missing = d[d.auroc.isna()]
    assert len(missing) == 60, "2 arms x 10 reps x 3 models on that one fold"
    assert set(missing.held_out_paper) == {"CHEMBL4219231"}
    assert set(zip(missing.split, missing.seed)) == {("paper_lopo", 8)}


@summary
def test_paper_lopo_contributes_ten_usable_folds_not_eleven(measured):
    """The consequence of the above, which every per-fold count on that arm inherits."""
    power = measured[measured.section == "power"]
    assert (power.folds_now == 10).all(), "the power table must be computed on the usable folds"


# ---------------------------------------------------------------- retuned against pinned

COMPARE = Path(__file__).resolve().parents[1] / "results" / "tuning_variation_tg2.csv"
compared = pytest.mark.skipif(not COMPARE.exists(), reason="the fixed sweep has not been run here")


@pytest.fixture(scope="module")
def tuning():
    return pd.read_csv(COMPARE)


@compared
def test_the_fixed_sweep_is_the_same_shape_as_the_tuned_one():
    """The comparison is only meaningful if both sweeps cover the same cells."""
    f = pd.read_csv(COMPARE.with_name("ranking_stability_fixed_tg2.csv"))
    t = pd.read_csv(COMPARE.with_name("ranking_stability_tg2.csv"))
    assert len(f) == len(t) == 1860
    key = ["arm", "rep", "model", "split", "seed"]
    assert set(map(tuple, f[key].to_numpy())) == set(map(tuple, t[key].to_numpy()))


@compared
def test_pinning_the_configuration_does_not_rescue_any_comparison(tuning):
    """Section 9.4, the conclusion: zero of twelve intervals exclude zero under either condition."""
    p = tuning[tuning.section == "paired"]
    assert len(p) == 12 and set(p.sweep) == {"tuned", "fixed"}
    assert p.crosses_zero.all(), "no clustered interval may exclude zero in either sweep"


@compared
def test_pinning_helps_scaffold_and_hurts_publication_held_out(tuning):
    """Section 9.2. The protocols answer differently, which is why they are reported apart."""
    f = tuning[(tuning.section == "floor") & (tuning.range_tuned > 0)]
    scaf = f[f.split == "scaffold"]
    assert (scaf.range_fixed < scaf.range_tuned).all(), "every scaffold cell must tighten"
    assert scaf.range_fixed.mean() < scaf.range_tuned.mean() / 1.5, "and roughly halve"

    s = tuning[tuning.section == "sign"]
    lopo, scaffold = s[s.split == "paper_lopo"], s[s.split == "scaffold"]
    assert lopo.flips_fixed.sum() > lopo.flips_tuned.sum(), (
        "pinning must increase reversals on paper_lopo, which is the finding")
    assert lopo.flips_fixed.all(), "all six paper_lopo pairs reverse once pinned"
    assert scaffold.flips_fixed.sum() == scaffold.flips_tuned.sum(), "scaffold is unchanged"


@compared
def test_the_sampling_term_is_not_moved_by_how_the_model_is_configured(tuning):
    """It is a property of which publications exist. If pinning moved it, something is wrong."""
    v = tuning[tuning.section == "variance"]
    for split, g in v.groupby("split"):
        a, b = g.sd_between_tuned.mean(), g.sd_between_fixed.mean()
        assert abs(a - b) < 0.05, f"{split}: sampling sd moved {a:.4f} -> {b:.4f}"
