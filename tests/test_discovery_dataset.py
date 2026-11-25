"""The identity rule and the separation guarantee behind the discovery dataset.

Two things have to hold, and both are properties a future edit could break silently.

**The identity rule.** Everything in `docs/discovery_feasibility_2026-11-25.md` turns on matching
molecules on the stereo-free canonical SMILES of the largest fragment: the committed 720-molecule
set carries no stereochemistry on its PubChem half, so a stereo-resolved copy of a held molecule is
an enrichment of it, not a new molecule. If `strip_stereo` ever stopped stripping, every "new
molecule" count in that report would inflate.

**The separation guarantee.** The discovery phase must not write into the evaluation phase's data.
`data/raw/` holds the files every result in `docs/paper.md` is keyed to, so the fetch scripts'
default output directories are asserted here rather than left to a reviewer's eye.

The built dataset's own invariants are checked when it exists; they are skipped rather than failed
when it does not, because the CSVs are regenerable from the network and are not required for the
rest of the suite to pass.
"""
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_discovery_sources import strip_stereo  # noqa: E402

MEAS = "data/discovery/processed/tg2_discovery_v1_measurements.csv"


def test_strip_stereo_removes_stereochemistry():
    flat = "O=C(NC(Cc1ccccc1)C(=O)NCC1CC(Br)=NO1)OCc1ccccc1"
    chiral = "O=C(N[C@@H](Cc1ccccc1)C(=O)NCC1CC(Br)=NO1)OCc1ccccc1"
    assert strip_stereo(chiral) == strip_stereo(flat)
    assert "@" not in strip_stereo(chiral)


def test_strip_stereo_removes_double_bond_geometry():
    assert strip_stereo("CCOC(=O)/C=C/CCN") == strip_stereo("CCOC(=O)C=CCCN")


def test_strip_stereo_distinguishes_different_molecules():
    assert strip_stereo("c1ccccc1O") != strip_stereo("c1ccccc1N")


def test_strip_stereo_keeps_the_largest_fragment():
    """A counterion must not become part of the identity, exactly as src.data.chem.canonical does
    for the committed set: 18 TG2 entries are salts."""
    assert strip_stereo("c1ccccc1O.Cl") == strip_stereo("c1ccccc1O")


def test_strip_stereo_returns_none_on_garbage():
    assert strip_stereo("not a molecule") is None


def test_discovery_fetchers_default_outside_the_committed_data_tree():
    """The evaluation phase's raw data is what every published number is keyed to."""
    import fetch_bindingdb
    import fetch_pubchem_tg2

    for mod in (fetch_bindingdb, fetch_pubchem_tg2):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        assert '"data/discovery/raw' in src, f"{mod.__name__} does not default into data/discovery"
    chembl = (Path(__file__).resolve().parents[1] / "scripts" / "fetch_chembl_tg2.py").read_text(
        encoding="utf-8")
    # --target all must stay the original five targets, or a re-run overwrites data/raw/chembl
    # with a different set of files.
    assert 'ORIGINAL = ["f13a1", "tgm1", "tgm2", "tgm2_gp", "tgm3"]' in chembl


@pytest.mark.skipif(not os.path.exists(MEAS), reason="discovery dataset not built")
def test_built_measurements_carry_an_identity_and_a_target():
    m = pd.read_csv(MEAS, low_memory=False)
    assert m.flat_smiles.notna().all()
    assert m.smiles.notna().all()
    assert m.target.notna().all()
    assert m.source.isin(["chembl", "bindingdb", "pubchem"]).all()
    # the flat column must really be the stripped form of the spelling beside it
    sample = m.sample(min(40, len(m)), random_state=0)
    assert all(strip_stereo(r.smiles) == r.flat_smiles for r in sample.itertuples())


@pytest.mark.skipif(not os.path.exists(MEAS), reason="discovery dataset not built")
def test_committed_flag_agrees_with_the_committed_set():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.data import tg2

    held = {strip_stereo(s) for s in
            tg2.combined("classification", blank_qualifier=tg2.policy_for("tg2v2")).smiles}
    m = pd.read_csv(MEAS, low_memory=False)
    assert (m.flat_smiles.isin(held) == m.in_committed_720).all()
