"""The identity rules the discovery dataset is built on.

`src/data/identity.py` decides what counts as the same molecule, and three of its rules are
load-bearing for every count in the Stage D2 work:

  * stereochemistry never merges -- an unspecified record and a specified one share a constitution
    and stay different structures, so nothing in the pipeline can quietly decide which enantiomer
    an unspecified record "really" is;
  * the specification tier distinguishes `unspecified` from `achiral`, which is what makes that
    first rule checkable rather than a convention;
  * the largest fragment wins, so a counterion never enters the identity.

The relation labels are tested too, because the curated dataset's `relation_in_group` column is
what a later analysis would use to decide whether a group may be pooled.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.identity import TIERS, identify, relation  # noqa: E402

FLAT = "CC(N)C(=O)O"
S_ISOMER = "C[C@H](N)C(=O)O"
R_ISOMER = "C[C@@H](N)C(=O)O"


def test_stereoisomers_share_a_constitution_but_not_a_structure():
    a, b, c = identify(FLAT), identify(S_ISOMER), identify(R_ISOMER)
    assert a["constitution"] == b["constitution"] == c["constitution"]
    assert len({a["inchikey"], b["inchikey"], c["inchikey"]}) == 3


def test_tiers_separate_unspecified_from_achiral():
    assert identify(FLAT)["tier"] == "unspecified"
    assert identify(S_ISOMER)["tier"] == "fully_specified"
    assert identify("c1ccccc1")["tier"] == "achiral"
    assert identify("C[C@H](N)C(C)(O)C(N)C(=O)O")["tier"] == "partially_specified"


def test_double_bond_geometry_counts_as_stereochemistry():
    e = identify("CCOC(=O)/C=C/CCN")
    flat = identify("CCOC(=O)C=CCCN")
    assert e["tier"] == "fully_specified" and e["n_stereo_bonds"] == 1
    assert flat["tier"] == "unspecified" and flat["n_unassigned_bonds"] == 1
    assert e["constitution"] == flat["constitution"]
    assert e["inchikey"] != flat["inchikey"]


def test_ring_double_bonds_are_not_counted_as_unspecified():
    """Otherwise almost every aromatic or small-ring molecule would look under-specified and the
    `unspecified` tier would stop meaning anything."""
    assert identify("C1=CCCCC1")["tier"] == "achiral"
    assert identify("c1ccccc1O")["tier"] == "achiral"


def test_largest_fragment_wins():
    assert identify("c1ccccc1O.Cl")["inchikey"] == identify("c1ccccc1O")["inchikey"]
    assert identify("C[C@H](N)C(=O)O.O")["inchikey"] == identify(S_ISOMER)["inchikey"]


def test_flat_form_strips_stereochemistry():
    assert identify(S_ISOMER)["flat"] == identify(FLAT)["flat"]
    assert "@" not in identify(S_ISOMER)["flat"]


@pytest.mark.parametrize("bad", ["", "   ", "not a molecule", None, 7])
def test_unparseable_input_is_labelled_not_raised(bad):
    r = identify(bad)
    assert r["tier"] == "unparseable" and r["inchikey"] is None


def test_every_tier_returned_is_a_declared_tier():
    for smi in (FLAT, S_ISOMER, "c1ccccc1", "C[C@H](N)C(C)(O)C(N)C(=O)O", "junk"):
        assert identify(smi)["tier"] in TIERS


def test_relation_labels():
    a, b, c = identify(FLAT), identify(S_ISOMER), identify(R_ISOMER)
    assert relation([a["tier"]], [a["inchikey"]]) == "single"
    assert relation([b["tier"], b["tier"]], [b["inchikey"], b["inchikey"]]) == "identical"
    assert relation([a["tier"], b["tier"]], [a["inchikey"], b["inchikey"]]) == "stereo_refinement"
    assert relation([b["tier"], c["tier"]],
                    [b["inchikey"], c["inchikey"]]) == "genuine_stereoisomers"


def test_relation_does_not_call_two_partials_a_refinement():
    """Two partially specified records with no fully specified member cannot be ordered, so the
    group must not be labelled as though one refines the other."""
    p1, p2 = "C[C@H](N)C(C)(O)C(N)C(=O)O", "C[C@@H](N)C(C)(O)C(N)C(=O)O"
    a, b = identify(p1), identify(p2)
    assert a["tier"] == b["tier"] == "partially_specified"
    assert relation([a["tier"], b["tier"]], [a["inchikey"], b["inchikey"]]) == "mixed"
