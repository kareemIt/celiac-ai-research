"""Guards for the within-series SAR analysis and the proposals it builds.

A proposal is a molecule someone might synthesise, so the thing that matters most is that the
molecule written down is the molecule intended. Two construction bugs were caught here by the
round-trip check before anything was proposed, and both are pinned below:

  * building from a SMILES template, where `c1ccccc1` dropped into
    `C=CC(=O)N{ar}S(=O)(=O)...` attaches *ortho* rather than *para* -- it rebuilt 0 of 57
    members;
  * defining the first variable position as the six bare ring atoms, which made plain benzene,
    2-fluorobenzene and 3-chlorobenzene all `c1ccccc1`. That collapsed 17 real scaffolds to 3 and
    made the Boc group look as though it had 14 measurements spanning 2.4 log at one position.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from rdkit import Chem  # noqa: E402

from build_series_shortlist import (CORE_B_SMARTS, N4_IN_CORE, build, decompose,  # noqa: E402
                                    position_table)

# A real member of the series: para-substituted benzene, Boc on the distal piperazine nitrogen.
MEMBER = "C=CC(=O)Nc1ccc(S(=O)(=O)N2CCN(C(=O)OC(C)(C)C)CC2)cc1"
# The same compound with a chlorine on the ring: a different scaffold, not the same one.
MEMBER_CL = "C=CC(=O)Nc1ccc(S(=O)(=O)N2CCN(C(=O)OC(C)(C)C)CC2)cc1Cl"

CANDIDATES = ROOT / "results/series_candidates.csv"
SHORTLIST = ROOT / "results/series_shortlist.csv"
POSITIONS = ROOT / "results/series_sar_positions.csv"


def test_a_member_decomposes_and_rebuilds_to_itself():
    """The check that refused to let two broken constructions propose anything."""
    scaffold, r = decompose(MEMBER)
    assert scaffold and r
    from src.data import chem
    assert build(scaffold, r) == chem.canonical(MEMBER)


def test_the_rebuild_keeps_para_substitution():
    """An ortho/para slip produces a different compound with the same formula, which no mass or
    formula check would ever catch."""
    scaffold, r = decompose(MEMBER)
    out = build(scaffold, r)
    m = Chem.MolFromSmiles(out)
    # the acrylamide N and the sulfonyl S must sit 1,4 on the ring
    match = m.GetSubstructMatch(Chem.MolFromSmarts(CORE_B_SMARTS))
    assert match, "the rebuilt molecule no longer matches the series core"
    ring = list(match[5:11])
    n_at = [a.GetIdx() for a in m.GetAtomWithIdx(match[4]).GetNeighbors() if a.GetIdx() in ring]
    s_at = [a.GetIdx() for a in m.GetAtomWithIdx(match[11]).GetNeighbors() if a.GetIdx() in ring]
    assert len(n_at) == 1 and len(s_at) == 1
    path = Chem.GetShortestPath(m, n_at[0], s_at[0])
    assert len(path) == 4, f"attachments are {len(path) - 1} bonds apart, expected para (3)"


def test_a_ring_substituent_makes_a_different_scaffold():
    """The collapsing bug: these two differ only by a chlorine on the ring, and treating them as
    one position turns three distinct rings into a single over-measured entry."""
    s_plain, r_plain = decompose(MEMBER)
    s_cl, r_cl = decompose(MEMBER_CL)
    assert r_plain == r_cl, "the R group is identical in both"
    assert s_plain != s_cl, "the chlorine must land in the scaffold, not vanish"
    assert "Cl" in s_cl


def test_the_r_group_is_only_the_piperazine_substituent():
    """ReplaceCore would return the ring's chlorine as a second sidechain; it must not."""
    _, r = decompose(MEMBER_CL)
    assert r is not None
    assert "Cl" not in r
    m = Chem.MolFromSmiles(r)
    assert sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 0) == 1, "exactly one attachment"


def test_swapping_r_changes_only_r():
    scaffold, _ = decompose(MEMBER)
    _, other_r = decompose(
        "C=CC(=O)Nc1ccc(S(=O)(=O)N2CCN(C(=O)C3CCCC3)CC2)cc1")
    out = build(scaffold, other_r)
    assert out is not None
    m = Chem.MolFromSmiles(out)
    assert m.HasSubstructMatch(Chem.MolFromSmarts(CORE_B_SMARTS))
    assert m.HasSubstructMatch(Chem.MolFromSmarts("C(=O)C1CCCC1"))
    assert not m.HasSubstructMatch(Chem.MolFromSmarts("C(=O)OC(C)(C)C"))


def test_an_unbuildable_pair_returns_none_rather_than_a_wrong_molecule():
    assert build("not a smiles", "*C") is None
    assert build("*N1CCNCC1", "not a smiles") is None
    # two attachment points is not a single substituent
    assert build("*N1CCNCC1", "*CC*") is None


def test_position_table_ranks_by_best_potency_not_by_count():
    """Potency is a low IC50, so the table must sort ascending on log value."""
    d = pd.DataFrame({"g": ["a", "a", "b"], "log10_value_nM": [3.0, 2.0, 1.0]})
    t = position_table(d, "g")
    assert list(t.g) == ["b", "a"]
    assert t.best_log.iloc[0] == 1.0
    assert t[t.g == "a"].best_log.iloc[0] == 2.0
    assert t[t.g == "a"].n_measured.iloc[0] == 2


def test_n4_index_points_at_the_distal_piperazine_nitrogen():
    m = Chem.MolFromSmiles(MEMBER)
    match = m.GetSubstructMatch(Chem.MolFromSmarts(CORE_B_SMARTS))
    n4 = m.GetAtomWithIdx(match[N4_IN_CORE])
    assert n4.GetSymbol() == "N"
    # it carries the R group, so it has a neighbour outside the core
    assert any(nb.GetIdx() not in set(match) for nb in n4.GetNeighbors())


# --------------------------------------------------------------------------- recorded outputs

def test_no_proposal_repeats_a_measured_compound():
    if not (SHORTLIST.exists() and CANDIDATES.exists()):
        pytest.skip("the shortlist has not been built")
    prop = pd.read_csv(SHORTLIST)
    cand = pd.read_csv(CANDIDATES)
    assert not set(prop.smiles) & set(cand.smiles)


def test_every_proposal_rests_on_measured_halves():
    if not SHORTLIST.exists():
        pytest.skip("the shortlist has not been built")
    p = pd.read_csv(SHORTLIST)
    assert (p.scaffold_n_measured >= 2).all(), "a scaffold with one measurement is not support"
    assert (p.r_n_measured >= 1).all()
    assert p.nearest_similarity.between(0, 1).all()


def test_the_candidate_table_contains_only_measurements():
    """The candidates are the shortlist, and a prediction must never appear among them."""
    if not CANDIDATES.exists():
        pytest.skip("the shortlist has not been built")
    c = pd.read_csv(CANDIDATES)
    assert (c.evidence == "measured").all()
    assert "predicted_nM" not in c.columns
    assert c.measured_IC50_nM.gt(0).all()


def test_the_scaffold_position_did_not_collapse():
    """Three scaffolds would mean the ring-substituent bug is back."""
    if not POSITIONS.exists():
        pytest.skip("the shortlist has not been built")
    pos = pd.read_csv(POSITIONS)
    assert len(pos) > 3, f"only {len(pos)} scaffolds: ring substituents are being dropped again"
