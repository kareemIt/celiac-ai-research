"""The ordinal potency objective's three correctness properties, pinned.

These are the pre-training checks requested on 2026-11-16 before any GPU time is spent:
  * the 57 censored negatives are placed by their own bound, not by assumption (item 2)
  * the objective respects the ORDER of the levels rather than treating them as unrelated (item 3)
  * every arm sees the same molecules, the same splits and the same bin definition (item 4)
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import chem, ordinal, tg2  # noqa: E402

SEEDS = range(10)


@pytest.fixture(scope="module")
def tg2v2():
    t = tg2.combined("classification", blank_qualifier="exact")
    return t.smiles.tolist(), t.y.to_numpy()


# --- item 2: labels, and the censored negatives ------------------------------------------------

def test_every_molecule_gets_a_level_and_the_set_is_still_720(tg2v2):
    smiles, y = tg2v2
    assert len(smiles) == 720
    tr, _, _ = chem.scaffold_split(smiles, seed=0)
    lv, _, _ = ordinal.levels(smiles, [smiles[i] for i in tr])
    assert len(lv) == 720 and lv.notna().all()
    assert set(lv.unique()) <= set(range(ordinal.K))


def test_the_57_censored_negatives_are_placed_by_their_bound(tg2v2):
    """Their pIC50 CEILING must sit below the first bin edge, on every seed. If it did not, putting
    them in the bottom level would assert a potency the data does not support."""
    smiles, y = tg2v2
    measured = ordinal.pic50()
    missing = [s for s in smiles if s not in measured.index or not np.isfinite(measured[s])]
    assert len(missing) == 57, f"expected 57 molecules with no pIC50, found {len(missing)}"
    assert y[[smiles.index(s) for s in missing]].sum() == 0, "a censored molecule is labelled active"

    ceil = ordinal.censored_bounds()
    for seed in SEEDS:
        tr, _, _ = chem.scaffold_split(smiles, seed=seed)
        lv, e, placed = ordinal.levels(smiles, [smiles[i] for i in tr])
        assert sorted(placed) == sorted(missing)
        assert (lv[missing] == ordinal.BOTTOM).all()
        assert ceil[missing].max() < e[0], (
            f"seed {seed}: a censored ceiling {ceil[missing].max():.2f} is not below edge {e[0]:.2f}")


def test_a_censored_bound_that_is_too_weak_raises_instead_of_guessing(tg2v2, monkeypatch):
    """A '>1 uM' bound proves the molecule is inactive but says nothing about WHICH inactive level
    it belongs to, so it must raise rather than default to the bottom."""
    smiles, _ = tg2v2
    measured = ordinal.pic50()
    missing = [s for s in smiles if s not in measured.index or not np.isfinite(measured[s])]
    weak = ordinal.censored_bounds().copy()
    weak[missing[0]] = 5.9                       # a ">1.26 uM" bound: uninformative about the level
    monkeypatch.setattr(ordinal, "censored_bounds", lambda: weak)
    tr, _, _ = chem.scaffold_split(smiles, seed=0)
    with pytest.raises(ValueError, match="not below the first"):
        ordinal.levels(smiles, [smiles[i] for i in tr])


def test_levels_are_a_strict_refinement_of_the_binary_label(tg2v2):
    """Pinning an edge at pIC50 6.0 is what makes the binary endpoint fair: thresholding the
    ordinal readout must reproduce the stored label exactly, on every seed. Plain quantile edges
    scored 0.92-1.00 here, which would have handicapped the ordinal arm."""
    smiles, y = tg2v2
    for seed in SEEDS:
        tr, _, _ = chem.scaffold_split(smiles, seed=seed)
        lv, e, _ = ordinal.levels(smiles, [smiles[i] for i in tr])
        assert ordinal.CUT in e, f"seed {seed}: no bin edge at the binary threshold"
        derived = (lv.to_numpy() >= ordinal.LOW_LEVELS).astype(int)
        assert (derived == y).all(), f"seed {seed}: levels disagree with the binary label"


# --- item 3: the objective respects the ORDERING ------------------------------------------------

def test_soft_targets_decay_with_distance_and_are_distributions():
    t = ordinal.soft_targets([0, 2, 4])
    assert np.allclose(t.sum(1), 1.0)
    assert t[1].argmax() == 2
    # strictly decreasing away from the gold level in both directions
    assert t[1][2] > t[1][1] > t[1][0]
    assert t[1][2] > t[1][3] > t[1][4]


def test_small_tau_approaches_the_ordering_blind_one_hot():
    """tau is the knob that carries the ordering. As tau -> 0 the target becomes one-hot, which is
    the ordering-blind K-way cross-entropy the experiment is trying to improve on."""
    sharp = ordinal.soft_targets([2], tau=0.01)[0]
    assert sharp[2] > 0.999
    assert np.allclose(sharp[[0, 1, 3, 4]], 0, atol=1e-3)


def test_a_near_miss_costs_less_than_a_far_miss():
    """The property item 3 asks about. Under a one-hot target these two losses would be IDENTICAL;
    under the ordered target the adjacent prediction must be cheaper."""
    gold = 2
    target = ordinal.soft_targets([gold])[0]
    # Both predictions put the SAME mass (0.40) on the gold level and differ only in where the rest
    # sits: adjacent to it, or two levels away. That is what isolates ordering from accuracy.
    near = np.array([0.01, 0.29, 0.40, 0.29, 0.01])
    far = np.array([0.29, 0.01, 0.40, 0.01, 0.29])
    assert near.sum() == pytest.approx(1.0) and far.sum() == pytest.approx(1.0)
    assert near[gold] == far[gold]

    onehot = np.eye(ordinal.K)[gold]
    assert -(onehot * np.log(near)).sum() == pytest.approx(-(onehot * np.log(far)).sum()), \
        "the ordering-blind loss should be unable to tell these two apart"
    assert -(target * np.log(near)).sum() < -(target * np.log(far)).sum(), \
        "the ordered loss must prefer the near miss"


def test_expected_level_and_binary_score_read_the_distribution_as_ordered():
    p = np.array([[1.0, 0, 0, 0, 0], [0, 0, 0, 0, 1.0], [0.2, 0.2, 0.2, 0.2, 0.2]])
    assert ordinal.expected_level(p).tolist() == pytest.approx([0.0, 4.0, 2.0])
    # P(potent) is the mass at or above the threshold level
    assert ordinal.binary_score(p).tolist() == pytest.approx([0.0, 1.0, 0.6])


def test_expected_level_is_monotone_under_shifting_mass_upward():
    lo = ordinal.expected_level(np.array([[0.6, 0.4, 0, 0, 0]]))[0]
    hi = ordinal.expected_level(np.array([[0.4, 0.6, 0, 0, 0]]))[0]
    assert hi > lo


# --- item 4: arm parity -------------------------------------------------------------------------

def test_bin_edges_use_training_molecules_only(tg2v2):
    """Quantile edges fit over the whole set would leak the test fold's potency distribution into
    the training target. Perturbing a held-out molecule's pIC50 must not move the edges."""
    smiles, _ = tg2v2
    tr, va, te = chem.scaffold_split(smiles, seed=0)
    train_smiles = [smiles[i] for i in tr]
    _, e_before, _ = ordinal.levels(smiles, train_smiles)
    measured = ordinal.pic50()
    held = next(smiles[i] for i in te if smiles[i] in measured.index)
    bumped = measured.copy()
    bumped[held] = 9.9
    import unittest.mock as mock
    with mock.patch.object(ordinal, "pic50", lambda *a, **k: bumped):
        _, e_after, _ = ordinal.levels(smiles, train_smiles)
    assert np.allclose(e_before, e_after), "a test molecule's potency moved the training bin edges"


def test_all_four_arms_share_molecules_and_levels(tg2v2):
    """Arms A-D differ only in the training target. The molecule set, the split and the bin
    definition must be identical, or a difference between arms is not attributable to the objective.
    """
    smiles, y = tg2v2
    for seed in SEEDS:
        tr, va, te = chem.scaffold_split(smiles, seed=seed)
        lv, e, _ = ordinal.levels(smiles, [smiles[i] for i in tr])
        # arm A (binary), B (ordinal), C (shuffled levels), D (coarse) all index the same molecules
        rng = np.random.default_rng(seed)
        shuffled = lv.to_numpy().copy()
        shuffled[tr] = rng.permutation(shuffled[tr])          # arm C: train fold only
        coarse = np.where(y == 1, ordinal.K - 1, 0)           # arm D
        assert len(lv) == len(shuffled) == len(coarse) == len(smiles)
        # arm C must preserve the level HISTOGRAM on the training fold and change only the pairing
        assert np.bincount(shuffled[tr], minlength=ordinal.K).tolist() == \
               np.bincount(lv.to_numpy()[tr], minlength=ordinal.K).tolist()
        # arm C must leave valid/test untouched, so the evaluation target is identical across arms
        assert (shuffled[va] == lv.to_numpy()[va]).all()
        assert (shuffled[te] == lv.to_numpy()[te]).all()
        # arm D is binary information expressed on the ordinal scale: only the extreme levels
        assert set(np.unique(coarse)) <= {0, ordinal.K - 1}


# --- output safety: extending a run must not discard the seeds already on disk ------------------

def test_write_csv_merges_instead_of_overwriting(tmp_path, monkeypatch):
    """`run_jev_ordinal.write_csv` is the only thing standing between a seeds 4-9 run and the
    deletion of seeds 0-3, so its merge semantics are pinned here rather than trusted.
    """
    pd = pytest.importorskip("pandas")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_jev_ordinal as run

    monkeypatch.setattr(run, "ROOT", tmp_path)
    (tmp_path / "results").mkdir()

    first = pd.DataFrame({"arm": ["B", "B"], "seed": [0, 1], "auroc": [0.9, 0.8]})
    run.write_csv(first, "B", "")
    run.write_csv(pd.DataFrame({"arm": ["B"], "seed": [4], "auroc": [0.7]}), "B", "")
    got = pd.read_csv(tmp_path / "results" / "jev_ordinal_B.csv")
    assert got.seed.tolist() == [0, 1, 4], "extending to a new seed dropped the earlier seeds"

    # a genuine rerun of one seed replaces that seed's row and leaves the others alone
    run.write_csv(pd.DataFrame({"arm": ["B"], "seed": [1], "auroc": [0.55]}), "B", "")
    got = pd.read_csv(tmp_path / "results" / "jev_ordinal_B.csv")
    assert got.seed.tolist() == [0, 1, 4]
    assert got.loc[got.seed == 1, "auroc"].iloc[0] == pytest.approx(0.55)
    assert got.loc[got.seed == 0, "auroc"].iloc[0] == pytest.approx(0.9)

    # a tagged run is a separate namespace: the 5-epoch diagnostic must never mix with the
    # matched 3-epoch experiment
    run.write_csv(pd.DataFrame({"arm": ["B"], "seed": [0], "auroc": [0.42]}), "B", "_ep5")
    assert pd.read_csv(tmp_path / "results" / "jev_ordinal_B.csv").seed.tolist() == [0, 1, 4]
    assert pd.read_csv(tmp_path / "results" / "jev_ordinal_B_ep5.csv").auroc.tolist() == [0.42]
