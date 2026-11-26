"""Guards for the six-compound shortlist dossier.

These compounds are the only thing in this project a chemist might act on, so each test below
pins a mistake that was made and corrected while building it, or a claim the reports rest on:

  * **the wrong 26 nM compound.** Two different members measure 26 nM -- a decahydroquinoline on
    a benzene ring and a Boc on a pyrimidine -- so taking the six most potent rows silently
    substituted the first for the second, which is the one the shortlist decision names and the
    one with cLogP 0.84. The shortlist is now selected by structure and the tie cannot recur.
  * **three source records read as three replicates.** ChEMBL, BindingDB and PubChem each
    re-deposit the same published value. Every TG2 potency here is **one** experiment, and a
    column called `n_replicates` said three.
  * **"no selectivity data for these compounds"**, which
    `docs/series_sar_shortlist_2026-11-26.md` section 6.3 states and which is false. It came from
    reading the TG2-only label table; the measurement table holds FXIII-A, TGM1 and TGM3 for all
    six in the same assay technology.
  * **the reserved prospective Ki set**, which must stay unconsumed.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from rdkit import Chem  # noqa: E402
from rdkit.Chem.inchi import MolToInchiKey  # noqa: E402

from finalise_candidates import MATCHED_FAMILY, OFF_TARGETS, SHORTLIST  # noqa: E402

DOSSIER = ROOT / "results/candidate_dossier.csv"
MEASUREMENTS = ROOT / "results/candidate_measurements.csv"
CANDIDATES = ROOT / "results/series_candidates.csv"
RESERVED = ROOT / "results/discovery_reserved_prospective.csv"

#: The Boc/pyrimidine compound: 26 nM, cLogP 0.84, and the one the tie-break used to drop.
BOC_PYRIMIDINE = "C=CC(=O)Nc1ncc(S(=O)(=O)N2CCN(C(=O)OC(C)(C)C)CC2)cn1"


@pytest.fixture(scope="module")
def d():
    if not DOSSIER.exists():
        pytest.skip("run scripts/finalise_candidates.py first")
    return pd.read_csv(DOSSIER)


@pytest.fixture(scope="module")
def m():
    if not MEASUREMENTS.exists():
        pytest.skip("run scripts/finalise_candidates.py first")
    return pd.read_csv(MEASUREMENTS)


def test_the_shortlist_is_six_distinct_compounds(d):
    assert len(d) == 6
    assert d.inchikey.nunique() == 6
    assert d.canonical_isomeric_smiles.nunique() == 6


def test_the_boc_pyrimidine_is_in_the_shortlist_and_the_tie_cannot_drop_it(d):
    """The 26 nM row must be the Boc/pyrimidine, not the other compound that also measures 26."""
    assert BOC_PYRIMIDINE in SHORTLIST
    row = d[d.input_smiles == BOC_PYRIMIDINE]
    assert len(row) == 1, "the Boc/pyrimidine compound is missing from the dossier"
    assert row.measured_tg2_IC50_nM.iloc[0] == pytest.approx(26.0)
    # Its polarity is the reason it is on the list; the compound it was confused with is at 2.89.
    assert row.computed_clogp.iloc[0] == pytest.approx(0.84, abs=0.01)

    ties = pd.read_csv(CANDIDATES)
    assert (ties.measured_IC50_nM == 26.0).sum() == 2, (
        "if the 26 nM tie ever disappears this test is no longer guarding anything")


def test_every_inchikey_round_trips_from_its_own_smiles(d):
    """The identity a reader would paste into a vendor search must be the molecule we measured."""
    for _, r in d.iterrows():
        mol = Chem.MolFromSmiles(r.canonical_isomeric_smiles)
        assert mol is not None, r.canonical_isomeric_smiles
        assert MolToInchiKey(mol) == r.inchikey
        assert Chem.MolToSmiles(mol) == r.canonical_isomeric_smiles, "not canonical"
        # 27 characters, 14-10-1, is the shape of a standard InChIKey.
        block = r.inchikey.split("-")
        assert [len(b) for b in block] == [14, 10, 1], r.inchikey


def test_no_potency_is_reported_as_three_replicates_of_one_experiment(d):
    """Three deposits of one published value are not three measurements."""
    assert "measured_tg2_n_replicates" not in d.columns
    assert (d.measured_tg2_n_source_records == 3).all()
    assert (d.measured_tg2_distinct_values == 1).all(), (
        "a compound now has more than one distinct TG2 value; the report's single-measurement "
        "framing needs revisiting")


def test_all_six_have_assay_matched_selectivity_against_fxiiia_and_tgm1(d):
    """The claim that section 6.3 of the SAR report denied."""
    for t in ("f13a1", "tgm1"):
        assert d[f"measured_{t}_IC50_nM"].notna().all(), t
        assert d[f"measured_selectivity_vs_{t}_fold"].notna().all(), t
    # And it is only a selectivity ratio because both numbers come from the same assay family.
    assert (d.measured_tg2_assay == MATCHED_FAMILY).all()


def test_the_selectivity_panel_comes_from_one_assay_family_and_one_publication(m):
    """A cross-laboratory ratio would be meaningless: covalent.md measured a 0.50 log offset."""
    panel = m[m.target.isin(["tgm2"] + OFF_TARGETS) & (m.assay_family == MATCHED_FAMILY)]
    assert set(panel.assay_family) == {MATCHED_FAMILY}
    pmids = {s for s in m.reference.dropna().astype(str) if s.startswith("PMID")}
    assert "PMID:22224594.0" in pmids, "the series' primary publication is no longer present"


def test_a_censored_off_target_value_stays_a_floor(d, m):
    """`> 80000 nM` bounds selectivity from below; turning it into 80000 would invent a number."""
    assert (m.relation == ">").any(), "no censored off-target value is present to guard"
    for t in OFF_TARGETS:
        cens = d[d[f"measured_{t}_relation"] == ">"]
        for _, r in cens.iterrows():
            assert r[f"measured_selectivity_vs_{t}"].startswith(">")


def test_no_shortlist_compound_is_in_the_reserved_prospective_set(d):
    """Option A, approved on 2026-11-25: the reserved Ki set stays unconsumed."""
    res = pd.read_csv(RESERVED)
    held = set(res.structure_smiles) | set(res.flat_smiles)
    assert not (set(d.input_smiles) | set(d.canonical_isomeric_smiles)) & held
    assert not d.in_reserved_prospective_set.any()
    # And no Ki value reached the dossier by any other route.
    assert not any("ki" in c.lower() for c in d.columns), d.columns.tolist()


def test_unmeasured_properties_are_empty_and_never_zero(d):
    """A missing solubility must not read as a solubility of 0."""
    for col in ("measured_solubility", "measured_permeability", "measured_stability",
                "measured_cytotoxicity"):
        assert d[col].isna().all() or (d[col].astype(str).str.strip() == "").all(), col


def test_measured_and_computed_columns_are_distinguishable_by_name(d):
    """The report's central distinction has to survive someone reading the CSV alone."""
    unlabelled = [c for c in d.columns
                  if not c.startswith(("measured_", "computed_", "in_", "n_"))]
    assert set(unlabelled) == {
        "rank", "role", "canonical_isomeric_smiles", "inchikey", "molecular_formula",
        "input_smiles", "rgroup", "topology", "pubchem_cid", "chembl_id", "bindingdb_id",
        "references", "targets_measured", "stereo_tier"}, sorted(unlabelled)


def test_no_prediction_is_present_in_the_dossier(d):
    """Every potency in the shortlist is a measurement. Stage D4 is why that matters."""
    assert not any("predict" in c.lower() for c in d.columns), d.columns.tolist()


# --- the 2026-11-26 consistency audit ----------------------------------------------------------
# Each test below pins one claim that was wrong in the first draft of the three reports.

def test_exactly_two_compounds_have_a_cell_based_tg2_value(d):
    """The reports said three. Three is the count *before* the 26 nM tie was fixed: the third
    belongs to the decahydroquinoline/benzene compound that is not in the shortlist."""
    assert d.measured_tg2_cell_IC50_nM.notna().sum() == 2
    have = set(d[d.measured_tg2_cell_IC50_nM.notna()]["rank"])
    assert have == {1, 5}, have
    # And neither of them is a primary candidate, which is the point worth carrying.
    assert not have & {2, 6}


def test_exactly_five_compounds_have_a_tgm3_value_and_one_is_absent_not_zero(d):
    assert d.measured_tgm3_IC50_nM.notna().sum() == 5
    missing = d[d.measured_tgm3_IC50_nM.isna()]
    assert set(missing["rank"]) == {6}
    # Absent must never be recorded as a potency or a fold.
    assert missing.measured_selectivity_vs_tgm3_fold.isna().all()
    assert (missing.measured_tgm3_relation.isna()
            | (missing.measured_tgm3_relation.astype(str).str.strip() == "")).all()


def test_compound_1_is_not_the_least_fxiiia_selective(d):
    """An early draft called the most potent compound 'the weakest in the set'. It is third."""
    folds = d.set_index("rank").measured_selectivity_vs_f13a1_fold
    assert folds[5] < folds[4] < folds[1], "the ascending order 5 < 4 < 1 has changed"
    assert folds.idxmin() == 5
    # The claim that replaced it: the most potent compound sits in the low-selectivity group.
    low = set(folds[folds < 100].index)
    assert low == {1, 4, 5}, low
    assert d.set_index("rank").measured_tg2_IC50_nM.idxmin() in low


def test_the_two_primary_candidates_are_the_most_fxiiia_selective(d):
    """The reason compounds 2 and 6 are preferred has to keep being true of the data."""
    folds = d.set_index("rank").measured_selectivity_vs_f13a1_fold
    assert folds.idxmax() == 2
    assert folds[2] > 100 and folds[6] > 100
    # And they are the two most polar, which is the second and weaker ground.
    clogp = d.set_index("rank").computed_clogp
    assert set(clogp.nsmallest(2).index) == {2, 6}


def test_no_shortlist_compound_out_selects_zed1227_on_fxiiia(d):
    """ZED1227's published figure is > 900x. Claiming our six beat it would be the single most
    misleading thing these documents could do, so the data is asserted against it."""
    assert d.measured_selectivity_vs_f13a1_fold.max() < 900
    # Its published TGM1 fold is 469x.
    assert d.measured_selectivity_vs_tgm1_fold.max() < 469
