"""The provenance grouping the corrected sweep's error analysis rests on.

scripts/analyse_tg2v2_errors.py reports whether the models fail more often on the molecules the
label correction is responsible for. That claim is only as good as the grouping, so the grouping is
checked against the two label policies directly, and against the direction of the flips: the
analysis reads every flipped molecule as a missed active, which holds only while all 8 flips go
inactive -> active.
"""
import pytest

from scripts.analyse_tg2v2_errors import groups
from scripts.export_splits import dataset


@pytest.fixture(scope="module")
def tagged():
    return groups()


def test_groups_partition_the_corrected_dataset(tagged):
    corrected = dataset("exact")
    assert set(tagged.index) == set(corrected.smiles)
    assert tagged.value_counts().to_dict() == {"carried": 623, "new": 89, "flipped": 8}


def test_new_molecules_are_absent_from_the_old_policy(tagged):
    old = set(dataset("drop").smiles)
    assert not {s for s, g in tagged.items() if g == "new"} & old
    assert {s for s, g in tagged.items() if g in ("carried", "flipped")} <= old


def test_every_flip_goes_inactive_to_active(tagged):
    before = dataset("drop").set_index("smiles").y
    after = dataset("exact").set_index("smiles").y
    flipped = [s for s, g in tagged.items() if g == "flipped"]
    assert [(before[s], after[s]) for s in flipped] == [(0, 1)] * len(flipped)
