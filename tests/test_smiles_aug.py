"""Integrity checks for the augmentation policy, written before the arms were trained.

The experiment compares three arms that differ only in which spellings the model sees. Two ways it
could silently stop measuring that:

  * a "variant" that is a different molecule -- then the augmented arm trains on different
    chemistry, not a different spelling, and any gain is uninterpretable;
  * a spelling of a held-out molecule reaching the training fold -- direct leakage, and it would
    inflate exactly the metric the experiment reports.

Both are asserted here on cases chosen to break them: stereocentres, charges, isotopes, double-bond
geometry, and a deliberately constructed leak.
"""
import pytest

pytest.importorskip("rdkit")
from rdkit import Chem  # noqa: E402

from src.data import smiles_aug as aug  # noqa: E402

STEREO = "C[C@H](N)C(=O)O"
CHARGED = "[NH3+]CC([O-])=O"
ISOTOPE = "[13CH3]C(=O)O"
GEOMETRY = "F/C=C/F"
REAL = "C=CC(=O)NC1CCN(S(=O)(=O)c2ccc(C(=O)NCCc3cccc4c3OCO4)cc2)CC1"
TRICKY = [STEREO, CHARGED, ISOTOPE, GEOMETRY, REAL]


@pytest.mark.parametrize("smi", TRICKY)
@pytest.mark.parametrize("family", ["rooted", "random"])
def test_variants_preserve_the_molecule(smi, family):
    vs = (aug.rooted_variants(smi, 4) if family == "rooted"
          else aug.random_variants(smi, 4, seed=0))
    assert vs, f"no variants generated for {smi}"
    for v in vs:
        assert aug.same_molecule(smi, v), f"{family} variant changed the molecule: {smi} -> {v}"


@pytest.mark.parametrize("smi", TRICKY)
def test_variants_are_distinct_and_not_the_input(smi):
    for vs in (aug.rooted_variants(smi, 4), aug.random_variants(smi, 4, seed=0)):
        assert len(set(vs)) == len(vs)
        assert smi not in vs


def test_same_molecule_rejects_near_misses():
    """The check must fail on things a weaker one would pass: lost stereo, changed charge/isotope."""
    assert not aug.same_molecule(STEREO, "CC(N)C(=O)O")            # stereocentre dropped
    assert not aug.same_molecule(CHARGED, "NCC(=O)O")              # charges neutralised
    assert not aug.same_molecule(ISOTOPE, "CC(=O)O")               # isotope label dropped
    assert not aug.same_molecule(GEOMETRY, r"F/C=C\F")             # cis instead of trans
    assert not aug.same_molecule(STEREO, "C[C@@H](N)C(=O)O")       # inverted stereocentre
    assert aug.same_molecule(STEREO, STEREO)


def test_the_two_families_are_actually_different_generators():
    """An invariance gain measured on the training family's own spellings would be worthless."""
    rooted = set(aug.rooted_variants(REAL, 6))
    random_ = set(aug.random_variants(REAL, 6, seed=0))
    assert rooted and random_
    assert random_ - rooted, "every evaluation spelling was also a training spelling"


def test_both_families_are_deterministic():
    assert aug.rooted_variants(REAL, 4) == aug.rooted_variants(REAL, 4)
    assert aug.random_variants(REAL, 4, seed=3) == aug.random_variants(REAL, 4, seed=3)
    assert aug.random_variants(REAL, 4, seed=3) != aug.random_variants(REAL, 4, seed=4)


def test_augmentation_refuses_to_leak_a_held_out_molecule():
    """The guard that matters: a held-out molecule present in the training fold must raise.

    Constructed by putting the SAME molecule in both folds under two spellings, which is precisely
    the situation a careless augmentation would create.
    """
    smiles = [STEREO, aug.rooted_variants(STEREO, 1)[0], REAL]
    with pytest.raises(ValueError, match="leakage"):
        aug.augment_training_fold(smiles, train_idx=[0], held_out_idx=[1], k=4)

    # and the clean case goes through
    out = aug.augment_training_fold([STEREO, REAL], train_idx=[0], held_out_idx=[1], k=4)
    assert set(out) == {0} and out[0]


def test_augmentation_rejects_overlapping_folds():
    with pytest.raises(ValueError, match="share"):
        aug.augment_training_fold([STEREO, REAL], train_idx=[0, 1], held_out_idx=[1], k=2)


def test_single_atom_and_unparseable_molecules_yield_nothing():
    for bad in ("C", "not-a-molecule", ""):
        assert aug.rooted_variants(bad, 4) == []
        assert aug.random_variants(bad, 4, seed=0) == []


def test_policy_record_reports_what_was_generated():
    smiles = [STEREO, REAL, CHARGED]
    v = aug.augment_training_fold(smiles, train_idx=[0, 1], held_out_idx=[2], k=3)
    rec = aug.policy_record(3, [0, 1], v)
    assert rec["molecules"] == 2
    assert rec["variants_total"] == sum(len(x) for x in v.values())
    assert rec["k_requested"] == 3
    assert "rooted" in rec["family"] and "Random" in rec["eval_family"]


def test_a_variant_round_trips_through_rdkit_to_the_same_canonical_form():
    """Belt and braces: the property the whole experiment rests on, stated directly."""
    for smi in TRICKY:
        canon = Chem.MolToSmiles(Chem.MolFromSmiles(smi))
        for v in aug.rooted_variants(smi, 3) + aug.random_variants(smi, 3, seed=1):
            assert Chem.MolToSmiles(Chem.MolFromSmiles(v)) == canon
