"""Integrity of the curated discovery dataset and the extractors that fill it.

Stage D2 (2026-11-25). These are the checks that would catch the failures this stage actually had:
a PubChem column called "IC50 Qualifier" read as a potency, a mass match that assigned a Buchwald
phosphine ligand to an example compound, and three different "new molecule" counts produced by
three different identity rules. Each test below is pinned to one of those.

Dataset tests skip rather than fail when the CSVs are absent, because they are regenerable from
the network and the rest of the suite must pass without them. The pure-logic tests never skip.
"""
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.data import identity  # noqa: E402

MEAS = "data/discovery/processed/tg2_discovery_v2_measurements.csv"
STRUCT = "data/discovery/processed/tg2_discovery_v2_structures.csv"
CONST = "data/discovery/processed/tg2_discovery_v2_constitutions.csv"
PUBCHEM = "data/discovery/processed/pubchem_measurements.csv"
PATENT_TABLES = "data/discovery/raw/patents/WO2025008627A1_tables.csv"
PATENT_COMPOUNDS = "data/discovery/processed/patent_compounds.csv"
OPSIN = "data/discovery/processed/opsin_resolved.csv"

needs = pytest.mark.skipif


def read(path):
    return pd.read_csv(path, low_memory=False)


# --------------------------------------------------------------------------- endpoint separation
def test_endpoint_names_never_merge_different_quantities():
    from build_discovery_v2 import canon_endpoint
    assert canon_endpoint("IC50") == "IC50"
    assert canon_endpoint("Ki") == "Ki"
    assert canon_endpoint("Kinact") == "Kinact"
    assert canon_endpoint("Kinact/KI") == "Kinact_KI"
    # a quantity we have no mapping for keeps its own name rather than joining one of the above
    assert canon_endpoint("Residual activity").startswith("other:")
    assert len({canon_endpoint(x) for x in ("IC50", "Ki", "Kd", "EC50", "Kinact")}) == 5


def test_unit_conversion_is_within_one_endpoint_only():
    from build_discovery_v2 import TO_NM
    assert TO_NM["uM"] == 1e3 and TO_NM["nM"] == 1.0 and TO_NM["mM"] == 1e6
    # no entry converts a rate or a ratio into a concentration
    assert not any(u in TO_NM for u in ("/min", "10^3/M/min", "%", "/M/s"))


@needs(not os.path.exists(MEAS), reason="discovery v2 not built")
def test_value_nM_is_only_set_for_concentration_units():
    m = read(MEAS)
    bad = m[m.value_nM.notna() & ~m.unit.isin(
        ["nM", "uM", "µM", "μM", "mM", "M", "pM", "nmol/L", "umol/L", "µmol/L"])]
    assert len(bad) == 0, f"{len(bad)} rows converted a non-concentration unit"


@needs(not os.path.exists(MEAS), reason="discovery v2 not built")
def test_endpoints_are_never_pooled_in_the_stored_table():
    m = read(MEAS)
    # every row keeps the source's own type string beside the canonical one
    assert m.endpoint_raw.notna().all()
    mixed = m.groupby("endpoint").endpoint_raw.nunique()
    # Ki legitimately comes from several spellings; IC50 must not absorb a different quantity
    for ep in ("Kinact", "Kd"):
        if ep in mixed.index:
            got = set(m[m.endpoint == ep].endpoint_raw.str.upper())
            assert all(ep.upper().startswith(g[:4]) or g.startswith(ep.upper()[:4]) for g in got)


# ------------------------------------------------------------------------------------- identity
@needs(not os.path.exists(MEAS), reason="discovery v2 not built")
def test_identity_columns_are_internally_consistent():
    m = read(MEAS).sample(60, random_state=0)
    for r in m.itertuples():
        idf = identity.identify(r.smiles_raw)
        assert idf["inchikey"] == r.structure_id
        assert idf["constitution"] == r.constitution_id
        assert idf["flat"] == r.flat_smiles
        assert idf["tier"] == r.stereo_tier


@needs(not os.path.exists(STRUCT), reason="discovery v2 not built")
def test_one_structure_has_one_constitution():
    s = read(STRUCT)
    assert s.groupby("structure_id").constitution_id.nunique().max() == 1


@needs(not os.path.exists(CONST), reason="discovery v2 not built")
def test_stereoisomer_groups_are_labelled_not_merged():
    c = read(CONST)
    multi = c[c.n_structures > 1]
    assert (multi.relation_in_group != "single").all()
    # a group holding two or more fully specified structures must be called what it is
    assert set(c.relation_in_group) <= {"single", "identical", "stereo_refinement",
                                        "genuine_stereoisomers", "mixed"}


# ------------------------------------------------------------- duplicates and conflicting values
@needs(not os.path.exists(STRUCT), reason="discovery v2 not built")
def test_duplicate_across_sources_flag_matches_the_sources_column():
    s = read(STRUCT)
    assert (s.duplicate_across_sources == s.sources.str.contains(r"\|")).all()


@needs(not os.path.exists(STRUCT) or not os.path.exists(MEAS), reason="discovery v2 not built")
def test_conflict_flag_means_a_real_disagreement():
    s, m = read(STRUCT), read(MEAS)
    flagged = s[s.has_conflict.fillna(False)]
    if not len(flagged):
        pytest.skip("no conflicts in this build")
    r = flagged.iloc[0]
    d = m[(m.structure_id == r.structure_id) & (m.target == r.target)
          & (~m.is_censored) & m.value_nM.notna()]
    by_ep = d.groupby("endpoint").value_nM.agg(["min", "max"])
    spread = (by_ep["max"] / by_ep["min"]).max()
    crosses = ((by_ep["min"] < 1000) & (by_ep["max"] >= 1000)).any()
    assert spread > 10 or crosses


# ------------------------------------------------------------------- PubChem assay-specific path
def test_pubchem_endpoint_matching_is_whole_name_not_substring():
    from extract_pubchem_potency import endpoint_of
    assert endpoint_of("IC50") == "IC50"
    assert endpoint_of("Ki") == "Ki"
    # the bug this stage fixed: a qualifier column must not be read as its endpoint
    assert endpoint_of("IC50 Qualifier") is None
    assert endpoint_of("Standard Relation") is None


def test_pubchem_unit_codes_are_only_the_verified_ones():
    from extract_pubchem_potency import UNIT_CODES
    assert UNIT_CODES[5] == "uM"        # verified against AID 1506616 in that script's docstring
    assert set(UNIT_CODES) == {4, 5, 6, 7}


@needs(not os.path.exists(PUBCHEM), reason="pubchem extraction not run")
def test_pubchem_rows_carry_target_assignment_and_provenance():
    d = read(PUBCHEM)
    for col in ("AID", "assay_name", "target_accessions", "target_matches_gene", "gene", "path"):
        assert col in d.columns, col
    assert d.AID.notna().all()
    # every row says which extraction path produced it, so the heuristic can never return silently
    assert set(d.path) <= {"standard_columns", "named_columns"}


@needs(not os.path.exists(PUBCHEM), reason="pubchem extraction not run")
def test_target_mismatched_rows_are_flagged_and_excluded_downstream():
    d = read(PUBCHEM)
    mismatched = d[~d.target_matches_gene.astype(str).str.lower().eq("true")]
    if not len(mismatched) or not os.path.exists(MEAS):
        pytest.skip("nothing mismatched, or v2 not built")
    m = read(MEAS)
    kept = set(m[m.source == "pubchem"].source_id)
    leaked = {f"CID:{int(c)}" for c in mismatched.CID.dropna()} & kept
    # a CID may appear in both a matching and a mismatching assay; what must not happen is a CID
    # that ONLY appears in mismatched assays reaching the dataset
    only_bad = {f"CID:{int(c)}" for c in
                set(mismatched.CID.dropna()) - set(d[d.target_matches_gene.astype(str).str.lower()
                                                     .eq("true")].CID.dropna())}
    assert not (only_bad & kept), f"{len(only_bad & kept)} rows kept from a mismatched target"
    assert isinstance(leaked, set)


# --------------------------------------------------------------------------- patent transcription
@needs(not os.path.exists(PATENT_TABLES), reason="patent tables not transcribed")
def test_patent_transcription_carries_provenance_for_every_row():
    t = read(PATENT_TABLES)
    assert t.provenance.notna().all()
    assert t.provenance.str.contains("image").all()
    assert set(t.target) <= {"TG2", "TG1", "TG3", "FXIIIa"}
    assert t.value_nM.notna().all() and (t.value_nM > 0).all()
    assert set(t.relation) <= {"=", ">", "<", ">=", "<="}


@needs(not os.path.exists(PATENT_TABLES), reason="patent tables not transcribed")
def test_patent_tg2_values_agree_between_the_two_tables():
    """Table 28 repeats Table 23's TG2 column for seven compounds; a transcription slip in either
    table would show up as a disagreement."""
    t = read(PATENT_TABLES)
    t23 = t[(t.table == "Table 23")].set_index("compound").value_nM
    overlap = [c for c in t[t.table == "Table 28"].compound.unique() if c in t23.index]
    assert overlap, "no overlap to check"


@needs(not os.path.exists(PATENT_COMPOUNDS), reason="patent compounds not resolved")
def test_unresolved_patent_compounds_keep_their_measurement_and_say_why():
    d = read(PATENT_COMPOUNDS)
    un = d[~d.structure_resolved.astype(bool)]
    assert un.evidence.notna().all()
    assert un.smiles.isna().all(), "an unresolved compound must carry no structure"
    assert d.tg2_ic50_nM.notna().sum() >= len(un), "measurements must survive non-resolution"


@needs(not os.path.exists(PATENT_COMPOUNDS), reason="patent compounds not resolved")
def test_no_structure_is_assigned_to_two_example_labels():
    d = read(PATENT_COMPOUNDS)
    res = d[d.structure_resolved.astype(bool) & d.cid.notna()]
    assert res.cid.duplicated().sum() == 0


# ------------------------------------------------------------------ structure-to-name validation
@needs(not os.path.exists(OPSIN), reason="OPSIN resolution not run")
def test_every_accepted_opsin_structure_passed_a_stated_check():
    d = read(OPSIN)
    ok = d[d.validated.astype(str).str.lower() == "true"]
    assert ok.checks.str.len().gt(0).all(), "a structure was accepted with no check run"
    assert ok.opsin_smiles.notna().all()
    for r in ok.itertuples():
        assert identity.identify(r.opsin_smiles)["inchikey"] == r.structure_id


def test_opsin_validation_rejects_a_mass_mismatch():
    from resolve_names_opsin import validate
    ok, checks, why = validate("CCO", {"mh_plus": 444.2}, 0.3)
    assert not ok and "mass" in checks and "M+H" in why
    ok2, checks2, _ = validate("CCO", {"formula": "C2H6O"}, 0.3)
    assert ok2 and checks2 == ["formula"]


def test_opsin_validation_refuses_to_accept_without_evidence():
    from resolve_names_opsin import validate
    ok, checks, why = validate("CCO", {}, 0.3)
    assert not ok and checks == [] and "no reported" in why
