"""The admission rules for optically recognised patent structures.

These test the decision logic, not the recognition model: they import `assess` and the scaffold
test from `scripts/recover_patent_structures.py`, which need only RDKit, so the suite runs in the
pinned research environment with no DECIMER, no TensorFlow and no model weights.

Each test is pinned to a way this could go wrong and silently put a wrong structure next to a real
measurement:

  * accepting on molecular mass alone -- Ex-3 and Ex-4 are regioisomers that share the formula
    C18H23N5O5S and are both reported near 422.2, so mass cannot tell them apart, and neither can
    Ex-18 and Ex-19;
  * accepting an intermediate -- several segments on these pages are starting materials with no
    acrylamide;
  * accepting a structure that contradicts the one OPSIN derived from the patent's own name;
  * trusting a page whose segment count no longer matches the transcribed map, which would shift
    every compound on it by one row.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from recover_patent_structures import assess, has_series_scaffold  # noqa: E402

from rdkit import Chem  # noqa: E402

# Ex-2 as recovered: acrylamide - glycinamide - piperazine - sulfonyl - methoxy-azaindole.
EX2 = "C=CC(=O)NCC(=O)N1CCN(CC1)S(=O)(=O)N2C=CC3=C2C=CN=C3OC"
# C14, the free-piperazine intermediate that shares a page with Ex-12.
INTERMEDIATE = "COC1=NC=NC2=C1SC=C2S(=O)(=O)N3CCNCC3"


def row(**kw):
    base = {"label": "Ex-2", "reported_mh_plus": 408.2, "visually_confirmed": "yes"}
    base.update(kw)
    return pd.Series(base)


def test_mass_alone_does_not_admit():
    """The whole point of the rule. A correct mass with nothing else behind it is a candidate,
    not a structure."""
    r = assess(EX2, row(visually_confirmed="no"), {}, 0.3)
    assert r["mass_ok"] is True
    assert r["scaffold_ok"] is True
    assert not r["admitted"]
    assert r["needs_manual_review"]
    assert "nothing independent of mass" in r["reason"]


def test_a_human_reading_of_the_drawing_admits():
    r = assess(EX2, row(), {}, 0.3)
    assert r["admitted"] and not r["needs_manual_review"]
    assert r["independent_evidence"] == "human reading of the drawing"


def test_an_opsin_inchikey_match_admits_even_without_a_reported_mass():
    """Ex-12 and Ex-17 sit on pages that print no m/z, and an exact match to the structure OPSIN
    derived from the patent's own name is stronger evidence than a mass would have been."""
    key = assess(EX2, row(), {}, 0.3)["inchikey"]
    r = assess(EX2, row(label="Ex-12", reported_mh_plus=float("nan"),
                        visually_confirmed="no"), {"Ex-12": key}, 0.3)
    assert r["opsin_check"] == "match"
    assert r["admitted"]
    assert r["independent_evidence"] == "opsin inchikey"


def test_a_structure_contradicting_the_patents_own_name_is_refused():
    r = assess(EX2, row(label="Ex-12"), {"Ex-12": "AAAAAAAAAAAAAA-BBBBBBBBBB-C"}, 0.3)
    assert not r["admitted"]
    assert "contradicts" in r["reason"]


def test_an_intermediate_without_the_warhead_is_refused():
    """C14 really is on the Ex-12 page, and it is not an example compound."""
    assert not has_series_scaffold(Chem.MolFromSmiles(INTERMEDIATE))
    r = assess(INTERMEDIATE, row(label="C14", reported_mh_plus=315.1), {}, 0.3)
    assert not r["admitted"]
    assert "intermediate or a mis-read" in r["reason"]


def test_a_wrong_mass_is_refused_even_with_a_human_reading():
    r = assess(EX2, row(reported_mh_plus=999.9), {}, 0.3)
    assert r["mass_ok"] is False
    assert not r["admitted"]
    assert "disagrees" in r["reason"]


def test_unparseable_output_is_refused_and_says_so():
    r = assess("C1CN(CCN1C(=O)CN[R5])S(=O)(=O)[R1]", row(), {}, 0.3)
    assert not r["parses"] and not r["admitted"]
    assert "does not parse" in r["reason"]
    r2 = assess(None, row(), {}, 0.3)
    assert not r2["parses"] and not r2["admitted"]


def test_mass_tolerance_matches_the_patents_one_decimal_place():
    """The patent prints m/z to one decimal, so a computed monoisotopic mass legitimately differs
    in the second decimal; 0.3 Da accepts that and still rejects a different compound."""
    r = assess(EX2, row(reported_mh_plus=408.2), {}, 0.3)
    assert r["mass_ok"] is True
    assert abs(r["computed_mh_plus"] - 408.2) < 0.3
    assert assess(EX2, row(reported_mh_plus=409.2), {}, 0.3)["mass_ok"] is False


# --------------------------------------------------------------------------- recorded outputs

RECOVERED = ROOT / "results/patent_ocsr_recovered.csv"
PAGE_MAP = ROOT / "data/discovery/raw/patents/WO2025008627A1_page_map.csv"


def test_the_page_map_has_no_duplicate_drawing_slots():
    """Two rows claiming the same (page, segment) would silently give one drawing two identities."""
    m = pd.read_csv(PAGE_MAP)
    assert not m.duplicated(["page", "segment_index"]).any()
    assert not m[m.kind == "example"].label.duplicated().any()


def test_every_admitted_structure_has_evidence_other_than_mass():
    if not RECOVERED.exists():
        pytest.skip("recovery has not been run")
    d = pd.read_csv(RECOVERED)
    adm = d[d.admitted]
    assert len(adm), "nothing admitted, which cannot be right"
    assert adm.independent_evidence.isin(["opsin inchikey",
                                          "human reading of the drawing"]).all()
    assert adm.scaffold_ok.all()


def test_the_positive_controls_reproduced_their_reference():
    """Ex-12 and Ex-17 have both a drawing and a name. If recognition stops reproducing them, the
    accuracy that licenses every other admission has changed."""
    if not RECOVERED.exists():
        pytest.skip("recovery has not been run")
    d = pd.read_csv(RECOVERED)
    controls = d[d.opsin_check != "no reference"]
    assert len(controls) >= 2
    assert (controls.opsin_check == "match").all(), \
        f"a positive control no longer matches: {controls[['label', 'opsin_check']].to_dict('records')}"


def test_recovered_structures_keep_their_measurement_and_their_novelty_flag():
    if not RECOVERED.exists():
        pytest.skip("recovery has not been run")
    d = pd.read_csv(RECOVERED)
    assert "tg2_ic50_nM" in d and "already_in_master" in d
    adm = d[d.admitted]
    # Table 23 skips a few examples, so some admitted structures carry no IC50 (Ex-19, Ex-30).
    # Those are a bonus, not a defect -- but every one of them must be named, so that a compound
    # silently losing its measurement cannot hide among them.
    missing = set(adm.loc[adm.tg2_ic50_nM.isna(), "label"])
    assert missing <= {"Ex-19", "Ex-30"}, f"unexpected admitted structure with no IC50: {missing}"
    assert adm.tg2_ic50_nM.notna().sum() == len(adm) - len(missing)


def test_no_stereochemistry_was_invented():
    """Only one drawing in this set states a configuration (Ex-19's alanine wedge). If a later run
    reports more stereocentres than the drawings carry, the model is inventing them."""
    if not RECOVERED.exists():
        pytest.skip("recovery has not been run")
    from src.data import identity
    d = pd.read_csv(RECOVERED)
    adm = d[d.admitted]
    # The *admitted* structure, not the model's raw output: where a human reading replaced a
    # failed recognition (Ex-32), the raw output is the rejected one and tells us nothing about
    # what entered the dataset.
    smiles = adm.admitted_smiles.fillna(adm.recognised_smiles) if "admitted_smiles" in adm \
        else adm.recognised_smiles
    tiers = [identity.identify(s)["tier"] for s in smiles]
    # Only Ex-19's drawing carries a configuration (a bold wedge on the alanine methyl).
    assert tiers.count("fully_specified") <= 1, dict(pd.Series(tiers).value_counts())
    assert tiers.count("achiral") >= len(tiers) - 1
