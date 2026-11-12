"""The two pieces of logic in the stability sweep that are not just plumbing.

`perturbed` defines what each arm actually varies, and `cluster_bootstrap` is what keeps the
intervals honest about dependence between molecules in one publication. Both are cheap to check
without any fitted result, so they are checked here rather than inferred from the sweep's output.
"""
import numpy as np
import pytest

from scripts.analyse_ranking_stability import cluster_bootstrap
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
