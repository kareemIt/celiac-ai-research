"""Canonical row ordering: the export must not depend on how the sources were concatenated.

The TG2 leave-one-publication-out mean moved 0.612 -> 0.668 between two label policies that agree
on every label, every fold and every publication, because 31 molecules gained a PubChem IC50 and so
moved from the ChEMBL block of `tg2.combined` into the PubChem block. A random forest's bootstrap
draws row *positions*, so the same seed on the same molecules built a different forest
(docs/determinism_2026-11-11.md).

`--order canonical` removes that degree of freedom. These cases pin the three claims the fix rests
on:

  1. invariance   -- permuting the input rows changes nothing about the exported file
  2. reordering   -- canonical and table order hold exactly the same rows, so no fold's membership
                     changed and no committed result is invalidated by adopting the new order
  3. containment  -- the canonical export never writes a committed table-order path

Only 3 seeds are exported here; the protocols that need no seed (paper_lopo) are covered in full.
"""
import numpy as np
import pandas as pd
import pytest

from scripts.export_splits import OUT, chembl_dataset, dataset, splits
from src.data import chem

SEEDS = range(3)
KEY = ["split_kind", "seed", "fold", "smiles"]


@pytest.fixture(scope="module")
def df():
    return dataset()                     # pinned to the superseded "drop" policy, as every caller is


@pytest.fixture(scope="module")
def canonical(df):
    return splits(df, SEEDS)             # canonical is the default


@pytest.fixture(scope="module")
def shuffled(df):
    """The same 631 molecules, concatenated in a different order."""
    perm = np.random.default_rng(0).permutation(len(df))
    return splits(df.iloc[perm].reset_index(drop=True), SEEDS)


def test_a_permuted_input_exports_byte_identically(canonical, shuffled):
    assert canonical.to_csv(index=False) == shuffled.to_csv(index=False)


def test_a_reversed_input_exports_byte_identically(df, canonical):
    rev = splits(df.iloc[::-1].reset_index(drop=True), SEEDS)
    assert canonical.to_csv(index=False) == rev.to_csv(index=False)


def test_table_order_is_not_invariant_so_the_fix_is_doing_something(df):
    """The control for the two cases above: without the fix, the permutation does show up."""
    perm = np.random.default_rng(0).permutation(len(df))
    a = splits(df, SEEDS, order="table")
    b = splits(df.iloc[perm].reset_index(drop=True), SEEDS, order="table")
    assert a.to_csv(index=False) != b.to_csv(index=False)


REPORTED = ("scaffold", "scaffold_pub", "paper_lopo")


@pytest.mark.parametrize("kind", REPORTED)
def test_canonical_is_a_pure_reordering_of_every_reported_protocol(df, canonical, kind):
    """No fold gained or lost a molecule, so adopting the order re-scores the same experiment.

    `chem.group_split` assigns whole Murcko-scaffold or publication groups, and which group a
    molecule belongs to is a property of the molecule, so only the stored order moves. If this ever
    fails, the canonical export is a different experiment and every comparison against a committed
    result needs re-deriving rather than re-ordering.
    """
    table = splits(df, SEEDS, order="table")
    a = table[table.split_kind == kind].sort_values(KEY, kind="stable").reset_index(drop=True)
    b = canonical[canonical.split_kind == kind].sort_values(KEY, kind="stable").reset_index(drop=True)
    assert a.fillna("~").equals(b.fillna("~"))


def test_the_random_arm_does_change_and_that_is_expected(df, canonical):
    """The one protocol whose membership moves, and the reason it is not a problem.

    `random` groups on `np.arange(len(df))` -- one group per row *position* -- so it is a split of
    positions, not of molecules, and reordering the table necessarily reassigns it. It is the
    leakage control, never reported as generalization (see the module docstring of export_splits),
    and in the canonical export it is reproducible like everything else. Pinned so that the one
    exception stays visible rather than being discovered later as drift.
    """
    table = splits(df, SEEDS, order="table")
    a = table[table.split_kind == "random"].sort_values(KEY, kind="stable").reset_index(drop=True)
    b = canonical[canonical.split_kind == "random"].sort_values(KEY, kind="stable").reset_index(drop=True)
    assert len(a) == len(b)
    assert not a.fillna("~").equals(b.fillna("~"))
    moved = set(map(tuple, a[KEY].to_numpy())) ^ set(map(tuple, b[KEY].to_numpy()))
    assert len(moved) == 1296        # of 1893 rows, at 3 seeds


def test_the_rows_really_are_sorted_within_every_fold(canonical):
    for _, g in canonical.groupby(["split_kind", "seed", "fold"], sort=False):
        assert list(g.smiles) == sorted(g.smiles)


def test_protocols_and_folds_keep_their_readable_grouping(canonical):
    """Sorting must not interleave the protocols or put test before train."""
    kind = canonical.split_kind
    assert kind.ne(kind.shift()).sum() == kind.nunique(), "a protocol's rows are not contiguous"
    first = canonical.drop_duplicates(["split_kind", "seed"]).fold.tolist()
    assert set(first) == {"train"}


def test_grouped_fold_membership_is_invariant_too(df):
    """paper_grouped is the one protocol whose membership could move: `deal_papers` breaks ties in
    `value_counts` by order of appearance. Exercised on CDK2, the target that actually uses it.
    """
    cdk2 = chembl_dataset("cdk2")
    perm = np.random.default_rng(1).permutation(len(cdk2))
    a = splits(cdk2, range(1), grouped_k=10)
    b = splits(cdk2.iloc[perm].reset_index(drop=True), range(1), grouped_k=10)
    assert a.to_csv(index=False) == b.to_csv(index=False)
    assert "paper_grouped" in set(a.split_kind)


def test_the_canonical_export_never_writes_a_committed_path():
    """results/splits_tg2.csv and splits_tg2v2.csv are the files every result in results/ was
    scored on. The canonical export has to land somewhere else."""
    committed = {OUT["table"].format(target=t) for t in ("tg2", "tg2v2")}
    assert {OUT["canonical"].format(target=t) for t in ("tg2", "tg2v2")}.isdisjoint(committed)


@pytest.mark.parametrize("tag", ["tg2", "tg2v2"])
@pytest.mark.parametrize("kind", REPORTED)
def test_the_committed_files_and_the_canonical_ones_are_the_same_folds(tag, kind):
    """The provenance claim, at the full 20 seeds rather than the 3 re-derived above.

    Every number in results/ was scored on the table-order file. If a reported protocol's folds
    differ between the two exports, adopting the canonical order silently changes what those
    numbers describe.
    """
    a = pd.read_csv(f"results/splits_{tag}.csv", low_memory=False)
    b = pd.read_csv(f"results/splits_{tag}_canonical.csv", low_memory=False)
    x = a[a.split_kind == kind].sort_values(KEY, kind="stable").reset_index(drop=True)
    y = b[b.split_kind == kind].sort_values(KEY, kind="stable").reset_index(drop=True)
    assert len(x) == len(y) > 0
    assert x.fillna("~").equals(y.fillna("~"))


def test_the_canonical_pair_no_longer_differs_in_stored_order():
    """What the fix was for: on the canonical exports the two label policies hold the publication
    arms in the same order, so a v1-vs-v2 comparison measures the policy and not the row order
    (docs/determinism_2026-11-11.md). Only `source`, which no model reads, still differs."""
    a = pd.read_csv("results/splits_tg2_canonical.csv", low_memory=False)
    b = pd.read_csv("results/splits_tg2v2_canonical.csv", low_memory=False)
    for arm in ("paper_lopo", "scaffold_pub"):
        x = a[a.split_kind == arm].reset_index(drop=True)
        y = b[b.split_kind == arm].reset_index(drop=True)
        assert list(x.smiles) == list(y.smiles), f"{arm}: stored order still differs"
        differing = [c for c in x.columns if not x[c].fillna("~").equals(y[c].fillna("~"))]
        assert differing == ["source"], f"{arm}: expected only 'source' to differ, got {differing}"


def test_an_unknown_order_is_refused(df):
    with pytest.raises(ValueError):
        splits(df, SEEDS, order="whatever")


def test_canonical_order_sorts_and_renumbers():
    d = pd.DataFrame({"smiles": ["CCO", "CC", "CCC"], "y": [1, 0, 1]})
    got = chem.canonical_order(d)
    assert got.smiles.tolist() == ["CC", "CCC", "CCO"]
    assert got.index.tolist() == [0, 1, 2]
    assert got.y.tolist() == [0, 1, 1]        # the payload travels with its molecule
