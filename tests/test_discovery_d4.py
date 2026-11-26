"""Guards for the patent-ranking, domain-lead, kinetic and strategy analyses.

Each test is pinned to a way one of these could mislead, and most of them to a mistake that was
actually made and corrected while building them:

  * scoring a tied prediction as a wrong answer, which put the no-information nearest-neighbour
    baseline at 0.012 pairwise accuracy and made it look catastrophically anti-correlated when in
    fact it had no opinion on 163 of 167 pairs;
  * reading an activity cliff as predicted because the sign was right, when the model reproduced
    2.3% of a 1.06-log difference;
  * computing a binary AUROC or enrichment on the patent set, which is single-class and where
    both are meaningless;
  * quoting the in-sample similarity-to-potency correlation (-0.670) without its
    publication-held-out counterpart (-0.172), a four-fold inflation caused by analogue series;
  * letting a patent constitution into training, or a reserved Ki constitution into a kinetic
    training set;
  * pooling kinact/KI values reported in /M/s with those in 10^3/M/min, a factor of 60.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_patent_ranking import pairwise_accuracy, top_k_recovery  # noqa: E402
from assess_kinetic_endpoints import RATIO_TO_K3, normalise, split_k_unspecified  # noqa: E402

PRED = ROOT / "results/patent_ranking_predictions.csv"
METRICS = ROOT / "results/patent_ranking_metrics.csv"
STRATA = ROOT / "results/domain_lead_strata.csv"
KIN = ROOT / "results/kinetic_endpoint_feasibility.csv"
STRAT = ROOT / "results/strategy_comparison.csv"


# --------------------------------------------------------------------------- ranking logic

def test_a_tie_is_not_counted_as_a_wrong_answer():
    """A predictor with no opinion must not be scored as if it had the wrong one."""
    y = np.array([0.0, 1.0, 2.0])
    flat = np.array([5.0, 5.0, 5.0])          # no opinion at all
    smis = ["CCO", "CCCO", "CCCCO"]
    pr = pairwise_accuracy(y, flat, smis, "atom_pair_2048", 0.0)
    assert len(pr), "the pairs should still be enumerated"
    assert pr.tied.all()
    assert pr.correct.isna().all(), "a tie has no correct/incorrect value"


def test_a_decided_pair_is_scored_on_direction():
    y = np.array([0.0, 2.0])
    good = np.array([0.0, 2.0])
    bad = np.array([2.0, 0.0])
    smis = ["CCO", "CCCO"]
    # bool(...) rather than `is True`: pandas stores these as numpy bools, and np.True_ is not True
    assert bool(pairwise_accuracy(y, good, smis, "atom_pair_2048", 0.0).correct.iloc[0])
    assert not bool(pairwise_accuracy(y, bad, smis, "atom_pair_2048", 0.0).correct.iloc[0])


def test_pairs_within_assay_noise_are_skipped():
    """Ordering two compounds that differ by 0.1 log is not a test of anything."""
    y = np.array([1.00, 1.05])
    pr = pairwise_accuracy(y, np.array([0.0, 1.0]), ["CCO", "CCCO"], "atom_pair_2048", 0.0)
    assert len(pr) == 0


def test_top_k_recovery_counts_the_most_potent_not_the_highest_score():
    """Potency is a low IC50, so both orderings ascend. A sign slip here would invert the metric."""
    y = np.array([0.0, 1.0, 2.0, 3.0])        # index 0 is the most potent
    perfect = np.array([0.0, 1.0, 2.0, 3.0])
    inverted = np.array([3.0, 2.0, 1.0, 0.0])
    assert top_k_recovery(y, perfect, ks=(2,))["top2_recovery"] == 1.0
    assert top_k_recovery(y, inverted, ks=(2,))["top2_recovery"] == 0.0


def test_top_k_recovery_is_undefined_when_the_set_is_smaller_than_k():
    assert np.isnan(top_k_recovery(np.array([1.0, 2.0]), np.array([1.0, 2.0]),
                                   ks=(5,))["top5_recovery"])


# --------------------------------------------------------------------------- unit handling

def test_second_order_rate_units_are_converted_not_pooled():
    """/M/s and 10^3/M/min differ by 60. Pooling them would be a 1.8-log error."""
    assert RATIO_TO_K3["/M/s"] == pytest.approx(0.06)
    assert RATIO_TO_K3["10^3/M/min"] == 1.0
    # the typeset variant is the same unit and must carry the same factor
    assert RATIO_TO_K3["10'3/M/min"] == RATIO_TO_K3["10^3/M/min"]
    sub = pd.DataFrame({"unit": ["/M/s", "10^3/M/min"], "value_raw": ["1000", "60"],
                        "assay_family": ["x", "x"], "reference": ["a", "b"],
                        "structure_id": ["s1", "s2"], "smiles": ["CCO", "CCO"],
                        "constitution_id": ["c1", "c2"]})
    norm, bad = normalise(sub, "Ratio")
    assert bad == 0
    # 1000 /M/s = 60000 /M/min = 60 x10^3/M/min, which is the second row's value
    assert norm.value_norm.iloc[0] == pytest.approx(norm.value_norm.iloc[1])


def test_an_unconvertible_unit_is_dropped_and_counted_not_assumed():
    sub = pd.DataFrame({"unit": ["parsecs", "/M/s"], "value_raw": ["1", "1000"],
                        "assay_family": ["x", "x"], "reference": ["a", "b"],
                        "structure_id": ["s1", "s2"], "smiles": ["CCO", "CCO"],
                        "constitution_id": ["c1", "c2"]})
    norm, bad = normalise(sub, "Ratio")
    assert bad == 1 and len(norm) == 1


def test_k_unspecified_is_two_endpoints_not_one():
    """Its rows carry both /min and 10^3/M/min, so it is a first- and a second-order constant
    filed together and must never be modelled as one quantity."""
    t = pd.DataFrame({"endpoint": ["K_unspecified"] * 3,
                      "unit": ["/min", "10^3/M/min", "10^3/M/min"]})
    first, second = split_k_unspecified(t)
    assert (first, second) == (1, 2)


def test_value_raw_is_coerced_rather_than_compared_as_text():
    sub = pd.DataFrame({"unit": ["/min", "/min"], "value_raw": ["0.9", "not a number"],
                        "assay_family": ["x", "x"], "reference": ["a", "b"],
                        "structure_id": ["s1", "s2"], "smiles": ["CCO", "CCO"],
                        "constitution_id": ["c1", "c2"]})
    norm, _ = normalise(sub, "Kinact")
    assert len(norm) == 1 and norm.value_norm.iloc[0] == pytest.approx(0.9)


# --------------------------------------------------------------------------- recorded outputs

def test_no_binary_metric_was_computed_on_the_all_active_patent_set():
    """The set is single-class, so AUROC is undefined and enrichment cannot exceed random."""
    if not METRICS.exists():
        pytest.skip("patent evaluation has not been run")
    m = pd.read_csv(METRICS)
    banned = {"auroc", "auprc", "ef_1", "ef_5", "ef_10", "precision_at_10"}
    assert not (banned & set(m.columns)), f"binary metric present: {banned & set(m.columns)}"


def test_the_patent_set_really_is_single_class():
    if not PRED.exists():
        pytest.skip("patent evaluation has not been run")
    p = pd.read_csv(PRED)
    assert (p.value_nM < 1000).all(), "if this fails, binary metrics become computable again"
    assert p.y_true.max() - p.y_true.min() > 1.5, "the rank test needs real dynamic range"


def test_no_patent_constitution_leaked_into_training():
    if not PRED.exists():
        pytest.skip("patent evaluation has not been run")
    from src.data import chem
    master = pd.read_csv(ROOT / "data/discovery/processed/tg2_master_labels.csv", low_memory=False)
    p = pd.read_csv(PRED)
    overlap = set(p.constitution_id) & set(master.constitution_id.dropna())
    assert not overlap, f"patent constitutions present in the master set: {sorted(overlap)[:5]}"
    assert chem is not None


def test_the_joint_domain_gate_is_reported_even_though_it_underperforms():
    """The joint gate is worse than similarity alone. That result must survive in the output --
    a later change that quietly drops the losing stratum would hide the finding."""
    if not STRATA.exists():
        pytest.skip("domain validation has not been run")
    s = pd.read_csv(STRATA).set_index("stratum")
    assert any(i.startswith("BOTH") for i in s.index)
    assert "everything" in s.index


def test_the_kinetic_assessment_records_the_cost_of_reservation():
    """Protecting the reserved Ki set is what removes most kinetic data; if that column stops
    being written, the trade-off becomes invisible."""
    if not KIN.exists():
        pytest.skip("kinetic assessment has not been run")
    k = pd.read_csv(KIN)
    assert "reserved_rows_dropped" in k
    kinetic = k[k.endpoint.str.startswith("kinact")]
    assert len(kinetic)
    assert kinetic.reserved_rows_dropped.sum() > 0, "reservation should have cost something"


def test_the_strategy_table_reports_the_held_out_similarity_not_the_in_sample_one():
    """-0.670 in-sample against -0.172 held out. Quoting the former is the single most
    misleading number available in this analysis."""
    if not STRAT.exists():
        pytest.skip("strategy comparison has not been run")
    s = pd.read_csv(STRAT).set_index("strategy")
    row = s.loc["ligand-based similarity"]
    assert "held-out" in str(row.statistic_name)
    assert float(row.key_statistic) > -0.5, "that looks like the in-sample figure"
