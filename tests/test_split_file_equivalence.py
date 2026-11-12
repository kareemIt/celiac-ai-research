"""What `splits_tg2.csv` and `splits_tg2v2.csv` really share on the publication arms.

docs/tg2v2_sweep_2026-11-11.md §2 called the two files "byte-identical" on `paper_lopo` and
`scaffold_pub`, and concluded from that that their v1-to-v2 score differences measure run-to-run
nondeterminism. They are not byte-identical. Aligned on (seed, fold, smiles) the labels, the fold
assignments, the publication column and the held-out publication all agree on every row -- so the
*experiment* is the same experiment -- but the `source` column differs on 341 of the 4,884
`paper_lopo` rows (31 distinct molecules of the 444), because under the corrected policy those
molecules gain a PubChem IC50 and `tg2.combined` emits the PubChem block before the ChEMBL block.
`export_splits.py` writes rows in table order, so the stored row order differs.

Row order is an input to a random forest: the bootstrap draw is taken over row positions. So the
0.612 -> 0.668 move is a deterministic consequence of reordering the training rows, not noise.
docs/determinism_2026-11-11.md measures it.

These tests pin the distinction, because the two statements lead to opposite conclusions and the
difference between them is invisible without this comparison.
"""
import pandas as pd
import pytest

V1, V2 = "results/splits_tg2.csv", "results/splits_tg2v2.csv"
PUB_ARMS = ("paper_lopo", "scaffold_pub")
KEY = ["seed", "fold", "smiles"]


@pytest.fixture(scope="module")
def splits():
    a = pd.read_csv(V1, low_memory=False)
    b = pd.read_csv(V2, low_memory=False)
    return a, b


def aligned(a, b, arm):
    x = a[a.split_kind == arm].sort_values(KEY, kind="stable").reset_index(drop=True)
    y = b[b.split_kind == arm].sort_values(KEY, kind="stable").reset_index(drop=True)
    return x, y


@pytest.mark.parametrize("arm", PUB_ARMS)
def test_the_publication_arms_are_the_same_experiment(splits, arm):
    """Same molecules, same labels, same folds, same publications: this part of §2 is right."""
    a, b = splits
    x, y = aligned(a, b, arm)
    assert len(x) == len(y)
    assert list(x.smiles) == list(y.smiles)
    for col in ("y", "fold", "seed", "paper", "held_out_paper"):
        assert x[col].fillna("~").equals(y[col].fillna("~")), f"{arm}: {col} differs"


@pytest.mark.parametrize("arm", PUB_ARMS)
def test_but_they_are_not_byte_identical_and_the_stored_order_differs(splits, arm):
    """The part of §2 that was wrong, and the reason the scores moved."""
    a, b = splits
    x_raw = a[a.split_kind == arm].reset_index(drop=True)
    y_raw = b[b.split_kind == arm].reset_index(drop=True)
    assert not x_raw.equals(y_raw), (
        f"{arm}: the two files now agree exactly. If the splits were regenerated, "
        "docs/determinism_2026-11-11.md needs revisiting -- it explains a difference "
        "that would no longer exist.")
    assert list(x_raw.smiles) != list(y_raw.smiles), f"{arm}: stored row order no longer differs"


def test_the_only_differing_column_is_source_and_it_moves_31_molecules(splits):
    a, b = splits
    x, y = aligned(a, b, "paper_lopo")
    differing = [c for c in x.columns if not x[c].fillna("~").equals(y[c].fillna("~"))]
    assert differing == ["source"], f"expected only 'source' to differ, got {differing}"
    rows = x.loc[x.source != y.source]
    assert len(rows) == 341                                 # rows, across the 11 folds
    assert len(rows.drop_duplicates("smiles")) == 31         # distinct molecules
    assert set(x.loc[x.source != y.source, "source"]) == {"chembl"}
    assert set(y.loc[x.source != y.source, "source"]) == {"pubchem"}


def test_the_scaffold_arm_really_is_a_different_experiment(splits):
    """By contrast: the arm the correction reaches gains molecules and flips labels, so its
    v1-to-v2 difference is a label-policy result and is reported as one."""
    a, b = splits
    x = a[a.split_kind == "scaffold"]
    y = b[b.split_kind == "scaffold"]
    assert y.smiles.nunique() - x.smiles.nunique() == 89
    lx = x.drop_duplicates("smiles").set_index("smiles").y
    ly = y.drop_duplicates("smiles").set_index("smiles").y
    shared = lx.index.intersection(ly.index)
    assert int((lx.loc[shared] != ly.loc[shared]).sum()) == 8
