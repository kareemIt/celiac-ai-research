"""run_uncertainty.py and run_calibration.py must not write the committed 631-molecule results.

Both derive their own splits from the label table rather than reading a split file, so neither was
covered by the target separation run_sota.py has. Both also called tg2.combined() with no policy
pinned, which after the blank-qualifier correction (docs/label_policy_fix_2026-11-11.md) made
BLANK_DEFAULT "exact": a plain run would have computed on 720 molecules and overwritten five files
describing the 631. These tests pin the mapping that fixes it.
"""
import pytest

from scripts import run_calibration, run_uncertainty

COMMITTED_UNCERTAINTY = ("results/uncertainty_conformal.csv",
                         "results/uncertainty_selective.csv",
                         "results/uncertainty_ensemble.csv")


def test_tg2_keeps_the_superseded_policy_and_the_committed_filenames():
    policy, *outs = run_uncertainty.target_paths("tg2")
    assert policy == "drop", "the committed uncertainty results are the 631-molecule policy"
    assert tuple(outs) == COMMITTED_UNCERTAINTY
    policy, out, scores = run_calibration.target_paths("tg2")
    assert policy == "drop"
    assert (out, scores) == ("results/calibration_tg2.csv", "results/jev_tg2_scores.csv")


def test_tg2v2_takes_the_corrected_policy_and_its_own_files():
    policy, *outs = run_uncertainty.target_paths("tg2v2")
    assert policy == "exact"
    assert not set(outs) & set(COMMITTED_UNCERTAINTY)
    assert all(o.endswith("_tg2v2.csv") for o in outs)
    policy, out, scores = run_calibration.target_paths("tg2v2")
    assert policy == "exact"
    # The Qwen score cache is keyed by SMILES, not by policy, so the corrected run needs the cache
    # computed on its own 720 molecules; the v1 cache covers only 631.
    assert (out, scores) == ("results/calibration_tg2v2.csv",
                             "results/jev_tg2_scores_tg2v2.csv")


def test_the_two_policies_really_do_give_different_molecule_counts():
    tg2 = pytest.importorskip("src.data.tg2")
    n = {p: len(tg2.combined("classification", blank_qualifier=p)) for p in ("drop", "exact")}
    assert n == {"drop": 631, "exact": 720}


def test_a_calibration_run_without_a_covering_score_cache_drops_the_qwen_arm(capsys):
    """jev_scores must skip rather than score 720 molecules against a 631-molecule cache."""
    import src.data.tg2 as tg2
    table = tg2.combined("classification", blank_qualifier="exact")
    got = list(run_calibration.jev_scores(table, [0], [1], [2], "results/jev_tg2_scores.csv"))
    assert got == []
    assert "skipping Qwen" in capsys.readouterr().out
