"""The IC50 conflict audit must find the documented conflicts and classify them the documented way.

docs/ic50_conflicts_2026-11-11.md rests on four countable claims: 15 molecules spanning >= 1.5 log,
12 of their labels decided by the aggregation rule, 5 traceable through ChEMBL, and all 5 of those
being a recombinant-enzyme value against a cell-based one. These pin the detectors that produced
them, so a loader or filter change cannot quietly restate the document.
"""
import numpy as np
import pytest

from scripts import audit_ic50_conflicts as aud


def test_unit_confusion_catches_a_thousandfold_pair_and_nothing_else():
    assert aud.unit_confusion([0.004, 4.0])              # exactly 1000x
    assert aud.unit_confusion([0.004, 3.9, 0.01])        # within tolerance, among others
    assert not aud.unit_confusion([0.01, 0.77])          # the recombinant/cell gap is ~77x
    assert not aud.unit_confusion([0.004, 66.5 / 4])     # 4000x is not a unit slip
    assert not aud.unit_confusion([1.0])                 # a single value has no pair


@pytest.fixture(scope="module")
def audited():
    tg2 = pytest.importorskip("src.data.tg2")
    raw = tg2.load_raw()
    spread, meas = aud.conflicted(raw, tg2.BLANK_DEFAULT)
    return spread, meas


def test_fifteen_molecules_span_at_least_the_documented_threshold(audited):
    spread, _ = audited
    assert len(spread) == 15
    assert spread.spread_log.min() >= aud.SPREAD_LOG
    assert spread.spread_log.max() == pytest.approx(4.25, abs=0.01)


def test_twelve_of_the_fifteen_labels_are_decided_by_the_aggregation_rule(audited):
    """The claim the document turns on: for these, "median" assigns the class rather than
    summarising agreeing replicates."""
    spread, meas = audited
    decided = 0
    for s in spread.index:
        v = meas.loc[meas.smiles == s, "Value"].to_numpy(dtype=float)
        sides = {float(x) <= aud.ACTIVE_UM for x in (v.min(), np.median(v), v.max())}
        decided += len(sides) > 1
    assert decided == 12


def test_the_traceable_conflicts_are_recombinant_against_cell_based(audited):
    """ChEMBL must still reproduce the same five spreads and still name the two assay systems."""
    spread, _ = audited
    cv = aud.chembl_view(set(spread.index))
    traceable = sorted(set(cv.smiles))
    assert len(traceable) == 5
    for s in traceable:
        g = cv[cv.smiles == s]
        chembl_spread = np.log10(g.value_um.max() / g.value_um.min())
        assert chembl_spread == pytest.approx(float(spread.loc[s, "spread_log"]), abs=0.01), (
            "ChEMBL no longer holds the same two measurements, so the assay descriptions no "
            "longer explain the PubChem spread")
        cell = g.assay_description.fillna("").str.contains(aud.CELLULAR, case=False, regex=True)
        assert cell.any() and (~cell).any(), f"{s} is no longer a cellular/non-cellular pair"


def test_the_loader_still_pools_the_cellular_arm():
    """Documented as an open defect, not fixed: if someone fixes it, this test should be the
    thing that notices, because §5 of the doc says fixing it makes a TG2v3."""
    u, cell, both, _other = aud.assay_provenance()
    assert int(cell.sum()) == 22
    assert len(both) == 22, "every cellular molecule also carries a non-cellular measurement"


def test_the_fxiiia_described_assay_is_still_one_assay_and_still_this_large():
    """13.3% of the usable ChEMBL TG2 rows. Pinned because it is the largest unresolved
    provenance question in the dataset, not because we know which way it resolves."""
    u, _cell, _both, other = aud.assay_provenance()
    assert int(other.sum()) == 68
    assert other.mean() == pytest.approx(0.133, abs=0.005)
    a = u[other]
    assert a.assay_chembl_id.nunique() == 1
    assert a.document_chembl_id.nunique() == 1
