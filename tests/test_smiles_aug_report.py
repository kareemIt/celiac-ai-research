"""The pilot-report checker has one subtle way of being wrong: reading a number that was already
rounded on its way to disk and rounding it again. smiles_aug_summary.csv is written with
.round(4), so arm A's 0.88354 is stored as 0.8835, which re-rounds to 0.883 rather than 0.884 --
a disagreement that looks like a stale report but is the checker's own fault. These pin the fix.
"""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

ROOT = os.path.join(os.path.dirname(__file__), "..")
PER_SEED = os.path.join(ROOT, "results", "smiles_aug_per_seed.csv")

pytestmark = pytest.mark.skipif(not os.path.exists(PER_SEED),
                                reason="pilot results not present in this checkout")


def test_arm_means_come_from_the_unrounded_per_seed_table():
    from check_smiles_aug_report import claims

    ps = pd.read_csv(PER_SEED).set_index(["arm", "seed"])
    want = ps.loc["smilesaug_A"].auroc_canonical.mean()
    got = dict((c[0], c[1]) for c in claims())["A canonical AUROC"]
    assert got == pytest.approx(want, abs=1e-12)
    # and specifically: not the value the rounded summary file would have given
    summary = os.path.join(ROOT, "results", "smiles_aug_summary.csv")
    if os.path.exists(summary):
        rounded = pd.read_csv(summary).set_index("arm").loc["smilesaug_A"].auroc_canonical
        if f"{rounded:.3f}" != f"{want:.3f}":
            assert f"{got:.3f}" == f"{want:.3f}" != f"{rounded:.3f}"


def test_every_claim_is_finite_and_labelled():
    from check_smiles_aug_report import claims

    for c in claims():
        label, value, dp = c[:3]
        assert isinstance(label, str) and label
        assert value == value, f"{label} is NaN"
        assert isinstance(dp, int)


def test_the_report_matches_its_tables():
    """The integration check: every recomputed number is present in the committed report."""
    from check_smiles_aug_report import REPORT, main

    if not os.path.exists(os.path.join(ROOT, REPORT)):
        pytest.skip("report not present")
    cwd = os.getcwd()
    try:
        os.chdir(ROOT)
        assert main() == 0
    finally:
        os.chdir(cwd)
