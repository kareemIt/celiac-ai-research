"""The properties docs/scaffold_conditioning_2026-11-17.md rests on.

Three things could make that document's conclusion wrong rather than merely weak: the per-publication
table could treat a molecule's ten seeds as ten observations (inflating every interval's precision),
the non-identifiability guard could silently return 0 instead of nan (turning "cannot be measured"
into "is zero"), or the paired bootstrap could resample the two models independently (making a
between-model difference interval meaningless). Each is pinned below.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyse_scaffold_conditioning import (  # noqa: E402
    MIN_MOLECULES,
    MIN_PUB,
    _partial,
    _pub_table,
    _rho,
    cluster_boot,
)

RESULTS = ROOT / "results"


def rows(paper, smiles, y, wrong, seeds=1):
    """One prediction frame, each molecule repeated across `seeds` folds with the same error."""
    f = pd.DataFrame({"paper": paper, "smiles": smiles, "y": y, "wrong": wrong})
    f = pd.concat([f.assign(seed=s) for s in range(seeds)], ignore_index=True)
    return f.drop(columns="paper"), dict(zip(smiles, paper))


def test_seeds_are_collapsed_before_any_publication_statistic():
    # The same molecules, scored identically in 1 fold and in 10, must give the same table.
    n = MIN_MOLECULES
    args = (["P"] * n, [f"C{i}" for i in range(n)], [1] * n, [1.0, 0.0] + [0.0] * (n - 2))
    one, paper_of = rows(*args, seeds=1)
    ten, _ = rows(*args, seeds=10)
    a, b = _pub_table(one, pd.Series(paper_of)), _pub_table(ten, pd.Series(paper_of))
    pd.testing.assert_frame_equal(a, b)
    assert a.molecules.iloc[0] == n, "molecules must count molecules, not (seed, molecule) rows"


def test_a_molecules_error_is_averaged_over_the_seeds_that_scored_it():
    # Wrong on 1 of 2 folds is half an error, not one error and not two rows.
    f = pd.DataFrame({"smiles": ["A", "A"], "y": [1, 1], "wrong": [1.0, 0.0], "seed": [0, 1]})
    f = pd.concat([f, pd.DataFrame({"smiles": [f"B{i}" for i in range(MIN_MOLECULES - 1)],
                                    "y": 1, "wrong": 0.0, "seed": 0})], ignore_index=True)
    paper_of = pd.Series({s: "P" for s in f.smiles.unique()})
    tab = _pub_table(f, paper_of)
    assert tab.molecules.iloc[0] == MIN_MOLECULES
    assert tab.fn_rate.iloc[0] == 0.5 / MIN_MOLECULES


def test_small_publications_are_dropped_at_the_phase_1_cutoff():
    n = MIN_MOLECULES
    smiles = [f"C{i}" for i in range(n + n - 1)]
    paper = ["BIG"] * n + ["SMALL"] * (n - 1)
    f, paper_of = rows(paper, smiles, [1] * len(smiles), [0.0] * len(smiles))
    assert _pub_table(f, pd.Series(paper_of)).paper.tolist() == ["BIG"]


def test_too_few_publications_is_nan_not_zero():
    # The far-similarity stratum in the real data has one qualifying publication. That must read as
    # "not identifiable", never as "no association".
    tab = pd.DataFrame({"paper": list("ABC"), "active_fraction": [0.1, 0.5, 0.9],
                        "fn_rate": [0.9, 0.5, 0.1]})
    r, n = _rho(tab, "fn_rate")
    assert np.isnan(r) and n == 3 < MIN_PUB


def test_a_constant_column_is_nan_not_zero():
    tab = pd.DataFrame({"paper": list("ABCDEF"), "active_fraction": [0.1] * 6,
                        "fn_rate": [0.9, 0.5, 0.1, 0.2, 0.3, 0.4]})
    assert np.isnan(_rho(tab, "fn_rate")[0])


def test_partialling_out_a_constant_leaves_the_plain_correlation():
    tab = pd.DataFrame({"paper": list("ABCDEF"), "active_fraction": [0.1, 0.3, 0.4, 0.6, 0.8, 0.9],
                        "fn_rate": [0.9, 0.7, 0.6, 0.4, 0.2, 0.1], "ctl": [1.0] * 6})
    assert _partial(tab, "ctl") == -1.0


def test_partialling_out_the_predictor_itself_removes_the_association():
    # Degenerate by construction: with the control equal to active_fraction there is nothing left to
    # correlate, and the function must say so rather than divide by zero.
    tab = pd.DataFrame({"paper": list("ABCDEF"), "active_fraction": [0.1, 0.3, 0.4, 0.6, 0.8, 0.9],
                        "fn_rate": [0.9, 0.7, 0.6, 0.4, 0.2, 0.1]})
    tab["ctl"] = tab.active_fraction
    assert np.isnan(_partial(tab, "ctl"))


def test_cluster_bootstrap_resamples_publications_and_is_reusable_for_pairing():
    tab = pd.DataFrame({"paper": list("ABCDEFGHIJKL"),
                        "active_fraction": np.linspace(0.05, 0.95, 12),
                        "fn_rate": np.linspace(0.95, 0.05, 12)})
    rng = np.random.default_rng(0)
    lo, hi, draws = cluster_boot(tab, lambda t: _rho(t, "fn_rate")[0], rng, draws=200)
    assert draws.shape == (200, 12)
    assert set(np.unique(draws)) <= set(tab.paper), "draws must be publication names"
    assert lo <= -0.9 and hi <= -0.9, "a perfect monotone table must bootstrap to near -1"
    # Reusing the same draws is what makes a between-model difference paired: identical draws in,
    # identical statistic out.
    again = cluster_boot(tab, lambda t: _rho(t, "fn_rate")[0], rng, papers=draws, draws=200)
    assert (again[0], again[1]) == (lo, hi)


def test_committed_reproduction_matches_phase_1_exactly():
    # Section 1 of the document claims the Phase 1 correlations were reproduced before anything was
    # conditioned on. If that ever stops being exact, the rest of the document is comparing against
    # a number nobody checked.
    f = pd.read_csv(RESULTS / "scaffold_cond_prior.csv")
    assert len(f) == 3
    for kind in ("fn_rate", "fp_rate"):
        np.testing.assert_allclose(f[f"rho_{kind}"], f[f"rho_{kind}_committed"], atol=1e-12)
