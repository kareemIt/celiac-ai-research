"""The FXIIIa-described TG2 assay: pin the evidence, so the verdict cannot drift silently.

`scripts/audit_fxiiia_annotation.py` concludes that ChEMBL assay CHEMBL5738621 carries the wrong
`assay_description` but the right target, and that its 67 molecules are TG2 measurements. The
conclusion rests on three countable facts and one molecule. If any of them changes -- a ChEMBL
refresh, a loader change, a re-curated document -- the verdict has to be re-argued rather than
inherited, and these cases are what force that.

See docs/fxiiia_annotation_2026-11-12.md.
"""
import numpy as np
import pandas as pd
import pytest

from scripts.audit_fxiiia_annotation import DOC, F13_ISO, SUSPECT, TG2_SIB, f13_raw, ic50
from src.data import chembl, tg2


@pytest.fixture(scope="module")
def tg():
    return chembl.load_raw()


@pytest.fixture(scope="module")
def f13():
    return f13_raw()


def test_the_block_is_still_an_eighth_of_the_usable_tg2_rows(tg):
    usable = chembl._usable(tg)
    sus = usable[usable.assay_chembl_id == SUSPECT]
    assert len(usable) == 556
    assert len(usable[usable.standard_relation == "="]) == 511      # the figure in the §6 note
    assert len(sus) == 70 and sus.smiles.nunique() == 67
    assert sus.assay_description.iloc[0].startswith("Isopeptidase Assay")
    assert "FXIIIa" in sus.assay_description.iloc[0]


def test_both_method_texts_appear_under_both_targets(tg, f13):
    """The reason this is shared methods text rather than a target swap: each target carries one
    assay described as the FXIIIa isopeptidase protocol and one described as TG2 transamidation."""
    both = pd.concat([tg.assign(file="tg2"), f13.assign(file="f13a1")])
    doc = both[both.document_chembl_id == DOC]
    assert set(doc.assay_chembl_id) == {SUSPECT, TG2_SIB, F13_ISO, "CHEMBL5738609"}
    kind = doc.groupby(["file", "assay_chembl_id"]).assay_description.first().str.startswith(
        "Isopeptidase")
    assert kind.groupby(level="file").sum().to_dict() == {"f13a1": 1, "tg2": 1}


def test_the_two_isopeptidase_assays_are_not_the_same_measurements(tg, f13):
    """A swapped target assignment would show up as equal values on the shared molecules."""
    c = pd.DataFrame({"a": ic50(tg, SUSPECT), "b": ic50(f13, F13_ISO)}).dropna()
    assert len(c) == 57
    assert int(np.isclose(c.a, c.b).sum()) == 0
    assert c.a.corr(c.b, method="spearman") == pytest.approx(0.489, abs=0.01)
    assert c.a.median() > c.b.median()        # TG2 the weaker side, as an FXIIIa programme implies


def test_the_one_independent_tg2_measurement_agrees_with_the_suspect_assay(tg, f13):
    """The discriminating fact, and the thinnest part of the argument: one molecule.

    CHEMBL4081588 has a TG2 IC50 of 45 nM in an unrelated document, the suspect assay reports 45 nM
    for it, and its FXIII-A record in the same document is censored at >10 nM. If the suspect
    assay held FXIIIa values, this agreement would be a coincidence.
    """
    usable = chembl._usable(tg)
    sus = usable[usable.assay_chembl_id == SUSPECT]
    other = usable[(usable.assay_chembl_id != SUSPECT) & (usable.document_chembl_id != DOC)]
    shared = set(sus.smiles) & set(other.smiles)
    assert len(shared) == 1
    smiles = shared.pop()
    assert sus.loc[sus.smiles == smiles, "molecule_chembl_id"].iloc[0] == "CHEMBL4081588"
    assert float(sus.loc[sus.smiles == smiles, "standard_value"].iloc[0]) == pytest.approx(45.0)
    assert float(other.loc[other.smiles == smiles, "standard_value"].iloc[0]) == pytest.approx(45.0)
    fx = chembl._usable(f13)
    fx = fx[(fx.assay_chembl_id == F13_ISO) & (fx.smiles == smiles)]
    assert fx.standard_relation.iloc[0] == ">"


def test_the_pubchem_export_offers_no_second_cross_check(tg):
    """Worth pinning because it is why one molecule is all the evidence there is."""
    usable = chembl._usable(tg)
    sus = usable[usable.assay_chembl_id == SUSPECT]
    pub = tg2.regression(tg2.load_raw(), blank_qualifier="exact")
    assert not set(sus.smiles) & set(pub.smiles)


@pytest.mark.parametrize("target,n,positives", [("tg2", 631, 302), ("tg2v2", 720, 372)])
def test_the_block_carries_a_sixth_of_the_positives_and_no_label_depends_on_mixing_it(
        tg, target, n, positives):
    """Why deleting the rows was never an option: 65 molecules exist only here and 86% are potent.

    `label flips == 0` is the other half of it -- no surviving molecule's label is decided by
    pooling this assay with another, so excluding it removes molecules rather than relabelling
    them. That is what makes a leave-it-out sensitivity arm clean.
    """
    policy = tg2.policy_for(target)
    full = tg2.combined("classification", blank_qualifier=policy)
    pubs = tg2.classification(tg2.load_raw(), blank_qualifier=policy)[["smiles", "y"]]
    kept = chembl.classification(tg[tg.assay_chembl_id != SUSPECT])
    kept = kept.loc[~kept.smiles.isin(pubs.smiles), ["smiles", "y"]]
    without = pd.concat([pubs, kept], ignore_index=True)
    assert len(full) == n and int(full.y.sum()) == positives
    only = full[~full.smiles.isin(without.smiles)]
    assert len(only) == 65
    assert int(only.y.sum()) == 56
    merged = full.merge(without, on="smiles", suffixes=("_with", "_without"))
    assert int((merged.y_with != merged.y_without).sum()) == 0


def test_the_swap_hypothesis_is_bounded_at_eleven_labels(tg, f13):
    """The alternative we reject is not free: it would move 11 of 63 labels, not all 67."""
    a = chembl.classification(tg[tg.assay_chembl_id == SUSPECT]).set_index("smiles").y
    fx = chembl._usable(f13)
    b = chembl.classification(fx[fx.assay_chembl_id == F13_ISO]).set_index("smiles").y
    j = pd.DataFrame({"a": a, "b": b}).dropna()
    assert len(j) == 63
    assert int((j.a != j.b).sum()) == 11


def test_the_block_is_its_own_leave_one_publication_out_fold():
    """So the audit's subject is also a whole evaluation fold, and a 86%-potent one."""
    s = pd.read_csv("results/splits_tg2_canonical.csv", low_memory=False)
    t = s[(s.split_kind == "paper_lopo") & (s.fold == "test") & (s.held_out_paper == DOC)]
    assert len(t) == 66
    assert t.y.mean() == pytest.approx(0.864, abs=0.005)
