"""Stage D3: the checks that would catch the failures this stage actually had.

Every test below is pinned to a real defect found while building the stage, not to a hypothetical:

  * a sentinel string written into the assay-family column made 19 provenance-free structures read
    as assay-matched;
  * `re.IGNORECASE` on the HRMS pattern let the `m` of `m / z` match the adduct `M`, so every
    sodiated formula was handed to the validator with the sodium still in it;
  * EBI answers an unparseable name with HTTP 404, which the resolver reported as "web service
    unreachable" -- a final verdict dressed up as a transient failure, and 54 names were retried
    for nothing;
  * a publication-held-out fold with one class killed the calibration pass outright;
  * a one-fold protocol produced a clustered "interval" that collapsed onto the point estimate and
    so declared a difference significant on a single observation;
  * MACCS is 167 bits, not the 166 its name says, so an unparseable molecule was padded one bit
    short of every other row.

Dataset-dependent tests skip when the CSVs are absent, as in `test_discovery_v2.py`; the
pure-logic tests never skip.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.data import assay, chem, protocols  # noqa: E402
from src.evaluation import metrics  # noqa: E402

MASTER_LABELS = ROOT / "data/discovery/processed/tg2_master_labels.csv"
MASTER_MEAS = ROOT / "data/discovery/processed/tg2_master_measurements.csv"


def need(path):
    if not path.exists():
        pytest.skip(f"{path.name} not built yet")
    return pd.read_csv(path, low_memory=False)


# --------------------------------------------------------------------------- assay families

def test_cell_based_beats_the_shared_readout_word():
    """A fluorescent transamidation assay run in HEK cells is a cell assay.

    CHEMBL2086255 reports CDKQBMPFADMQPE at 46 nM on recombinant TG2 and 1600 nM in HEK cells, both
    "by fluorescent transamidation assay". Matching on the word "fluorescent" would call those
    comparable and the 1.5-log gap a contradiction.
    """
    cell = assay.family("Inhibition of human TG2 in HEK cells by fluorescent transamidation assay")
    free = assay.family("Inhibition of human recombinant TG2 by fluorescent transamidation assay")
    assert cell == "cell_based"
    assert free == "fluor_transamidation"
    assert not assay.comparable(cell, free)
    assert not assay.is_cell_free(cell) and assay.is_cell_free(free)


def test_two_unknown_assays_are_not_a_match():
    """Every BindingDB row's description is just the target's name. Treating two of those as the
    same assay is what inflated the Stage D2 selectivity counts."""
    a = assay.family("Protein-glutamine gamma-glutamyltransferase 2")
    b = assay.family("Coagulation factor XIII A chain")
    assert a == b == assay.UNSPECIFIED
    assert not assay.comparable(a, b)
    assert not assay.is_cell_free(assay.UNSPECIFIED)


def test_missing_description_is_unspecified_not_an_error():
    for bad in (None, "", "   ", float("nan"), 7):
        assert assay.family(bad) == assay.UNSPECIFIED


# --------------------------------------------------------------------------- master labels

def test_no_sentinel_leaks_into_the_assay_family_column():
    """`label_assay_family` must hold a real family or nothing. A marker such as "censored_bound"
    there passes the `is this family named` test and silently marks the row assay-matched."""
    d = need(MASTER_LABELS)
    fams = set(d.label_assay_family.dropna())
    allowed = set(assay.CELL_FREE) | {assay.UNSPECIFIED, "cell_based"}
    assert fams <= allowed, f"unexpected values in label_assay_family: {fams - allowed}"


def test_assay_matched_implies_a_named_family():
    d = need(MASTER_LABELS)
    m = d[d.eligible_assay_matched]
    assert len(m), "nothing is assay-matched, which cannot be right"
    assert m.label_assay_family.notna().all()
    assert (m.label_assay_family != assay.UNSPECIFIED).all()


def test_provenance_free_rows_cannot_enter_a_publication_split():
    """The 214 committed-only structures carry a CID and no reference. Giving them a publication
    fold would put provenance-free rows into the one protocol that is about provenance."""
    d = need(MASTER_LABELS)
    noref = d[d.n_references.eq(0)]
    assert len(noref), "expected the committed PubChem half to have no references"
    assert not noref.eligible_publication_split.any()


def test_kinetic_endpoints_carry_no_potency_label():
    """Kinact and the rate ratios are not concentrations and have no 1 uM cut. A label on them
    would mean an endpoint had been converted into another."""
    d = need(MASTER_LABELS)
    kinetic = d[d.endpoint.isin(["Kinact", "Ratio", "K_unspecified", "kon", "other:k_off"])]
    if not len(kinetic):
        pytest.skip("no kinetic rows in the master table")
    assert kinetic.y.isna().all()


def test_irreducible_conflicts_are_kept_but_unlabelled():
    d = need(MASTER_LABELS)
    conf = d[d.label_note.eq("irreducible_conflict")]
    if not len(conf):
        pytest.skip("no irreducible conflicts in this build")
    assert conf.y.isna().all(), "a conflicting structure must not carry a class label"
    assert not conf.eligible_classification.any()


def test_the_union_is_still_1057_structures():
    """The number Stage D2 reported. If a later edit changes it, that is a finding, not a detail."""
    m = need(MASTER_MEAS)
    tg2m = m[m.target == "tgm2"]
    comm = set(tg2m.loc[tg2m.origin.astype(str).str.startswith("committed"), "structure_id"])
    disc = set(tg2m.loc[tg2m.origin == "discovery", "structure_id"])
    assert len(comm | disc) == 1057
    assert len(comm - disc) == 214


# --------------------------------------------------------------------------- protocols

def _toy():
    # Two stereoisomers of one compound (same constitution) cited by two different papers: the
    # exact arrangement that leaked in the committed 720 (paper section 3.4).
    return pd.DataFrame({
        "smiles": ["C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", "c1ccccc1O", "CCCCCCCC(=O)O",
                   "c1ccc(Cl)cc1", "CC(=O)Nc1ccccc1", "CCO", "c1ccncc1"],
        "constitution_id": ["QNAV", "QNAV", "ISWS", "FUZZ", "MVPP", "RZVH", "LFQS", "JUJW"],
        "primary_reference": ["P1", "P2", "P1", "P2", "P1", "P2", "P1", "P2"],
        "y": [1, 0, 1, 0, 1, 0, 1, 0],
    })


def test_a_constitution_cannot_straddle_a_fold():
    d = protocols.assign(_toy(), min_fold=2)
    for col in ("pub_fold", "scaffold_fold"):
        assert not protocols.check_no_leakage(d, col), col


def test_folds_exclude_held_constitutions_from_training():
    d = protocols.assign(_toy(), min_fold=2)
    for _, tr, te in protocols.folds(d, "pub_fold"):
        held = set(d.loc[te, "constitution_id"])
        assert not held & set(d.loc[tr, "constitution_id"])


def test_reserve_is_cross_endpoint():
    """149 of the 188 reserved Ki constitutions are also measured as Kinact or a rate ratio.
    Within-endpoint grouping does not see that; `reserve` is the step that does."""
    train = pd.DataFrame({"constitution_id": ["A", "B", "C", "D"], "y": [1, 0, 1, 0]})
    kept, dropped = protocols.reserve(train, pd.Series(["B", "D", "Z"]))
    assert dropped == 2
    assert set(kept.constitution_id) == {"A", "C"}


def test_temporal_yields_one_directed_split():
    """One split, and it has a direction: reversing it is not a second fold."""
    d = protocols.assign(_toy(), min_fold=2, years={"P1": 2010, "P2": 2020}, cut_year=2015)
    got = list(protocols.folds(d, "temporal_fold"))
    assert len(got) == 1 and got[0][0] == "post_cut"
    assert not protocols.check_no_leakage(d, "temporal_fold")


def test_a_shared_constitution_takes_its_earliest_year():
    """The toy's two stereoisomers of QNAV are cited by a 2010 paper and a 2020 one. The
    constitution must land wholly on the train side of a 2015 cut: dating each record separately
    would put one stereoisomer in training and its twin in the test set, which is the leak the
    whole grouping scheme exists to prevent."""
    d = protocols.assign(_toy(), min_fold=2, years={"P1": 2010, "P2": 2020}, cut_year=2015)
    qnav = d[d.constitution_id == "QNAV"]
    assert len(qnav) == 2
    assert set(qnav.const_year) == {2010}
    assert set(qnav.temporal_fold) == {"train"}


# --------------------------------------------------------------------------- metrics

def test_precision_at_k_is_nan_when_the_fold_is_shorter_than_k():
    """Computing P@10 over four molecules and reporting it beside a P@10 over forty would pool two
    different quantities under one name."""
    r = metrics.ranking([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1], ks=(2, 10))
    assert r["p_at_2"] == pytest.approx(0.5)
    assert np.isnan(r["p_at_10"])


def test_enrichment_is_one_for_a_random_ranking_and_undefined_without_actives():
    y = np.array([1, 0] * 50)
    perfect = metrics.ranking(y, np.where(y == 1, 1.0, 0.0), ef_fracs=(0.1,))
    assert perfect["ef_10"] == pytest.approx(2.0)      # base rate 0.5, top decile all active
    none = metrics.ranking(np.zeros(50, int), np.linspace(0, 1, 50), ef_fracs=(0.1,))
    assert np.isnan(none["ef_10"])


def test_cluster_ci_resamples_clusters_not_rows():
    """Two clusters that disagree must give a wide interval; molecule-level resampling would give a
    narrow one and overstate what the folds support."""
    vals = np.array([0.9] * 10 + [0.1] * 10)
    clust = np.array(["a"] * 10 + ["b"] * 10)
    _, lo, hi, n, nc = metrics.cluster_ci(vals, clust, n_boot=400)
    assert (n, nc) == (20, 2)
    assert hi - lo > 0.5


def test_cluster_ci_skips_undefined_folds_rather_than_scoring_them_zero():
    point, _, _, n, _ = metrics.cluster_ci(np.array([0.8, np.nan, 0.8]),
                                           np.array(["a", "b", "c"]), n_boot=100)
    assert point == pytest.approx(0.8)
    assert n == 2


def test_paired_difference_is_tighter_than_two_marginals():
    """The arms share each fold's difficulty, so the paired interval is the quantity the expansion
    decision rule is written against. Overlapping marginals do not mean the difference is zero."""
    a = np.array([0.50, 0.70, 0.90, 0.60, 0.80]) + 0.02
    b = np.array([0.50, 0.70, 0.90, 0.60, 0.80])
    c = np.array(list("abcde"))
    _, plo, phi, _, _ = metrics.paired_cluster_ci(a, b, c, n_boot=400)
    _, alo, ahi, _, _ = metrics.cluster_ci(a, c, n_boot=400)
    assert plo > 0, "a constant +0.02 difference must be detected"
    assert (phi - plo) < (ahi - alo)


# --------------------------------------------------------------------------- descriptors

def test_every_descriptor_has_a_consistent_width_including_unparseable_rows():
    """MACCS is 167 bits although it is called maccs_166. Padding an unparseable molecule to 166
    makes one row a different length from every other."""
    good = ["CCO", "c1ccccc1C(=O)N"]
    for kind in chem.DESCRIPTORS:
        ref = chem.features(good, kind)
        withbad = chem.features(good + ["not-a-smiles"], kind)
        assert withbad.shape[1] == ref.shape[1], kind
        assert withbad[-1].sum() == 0, kind


def test_features_matches_the_committed_morgan_helper():
    """Every committed result was produced through `chem.morgan`; the new path must be the same
    matrix, or Stage D3 is not comparable to the evaluation phase."""
    smis = ["CCO", "c1ccccc1C(=O)N", "CC(=O)Nc1ccc(O)cc1"]
    assert np.array_equal(chem.morgan(smis), chem.features(smis, "morgan_r2_2048"))


def test_bitvects_reports_a_gap_instead_of_an_empty_fingerprint():
    """An all-zero fingerprint is similar to nothing and would read as "outside the domain" rather
    than as "this molecule did not parse"."""
    assert chem.bitvects(["CCO", "not-a-smiles"])[1] is None


# --------------------------------------------------------------------------- extractors

def test_hrms_adduct_is_not_matched_by_the_m_of_m_over_z():
    """With re.IGNORECASE the lowercase `m` in `m / z` matched the adduct's `M`, so
    `(M + Na)+ calcd for ...Na` parsed as adduct `M` and the sodium stayed in the formula."""
    from extract_literature_names import find_hrms, neutral_formula
    body = ("HRMS (ESI-QTOF) m / z (M + Na) + calcd for C 19 H 27 N 3 O 5 Na: 400.1848, "
            "found: 400.1832.")
    m = find_hrms(body)
    assert m is not None
    formula, key = neutral_formula(m.group("adduct"), m.group("formula"))
    assert key == "m+na"
    assert formula == "C19H27N3O5", formula      # the sodium is gone


def test_hrms_handles_the_formula_before_the_adduct():
    from extract_literature_names import find_hrms, neutral_formula
    m = find_hrms("HRMS (EI) calc'd for C 14 H 11 F 5 O 2 [M] + : 306.0679, found: 306.0702.")
    assert m is not None
    assert neutral_formula(m.group("adduct"), m.group("formula"))[0] == "C14H11F5O2"


def test_an_unnormalisable_adduct_yields_no_formula_rather_than_a_guess():
    """A guessed formula would pass the resolver's strongest check for the wrong reason."""
    from extract_literature_names import neutral_formula
    formula, _ = neutral_formula("[M + NH4]", "C 19 H 27 N 3 O 5 N H 4")
    assert formula is None


def test_name_cleanup_strips_a_found_mass_and_a_reference_marker():
    from extract_literature_names import clean_name
    assert clean_name("344.1933. N -2-[4-x]propenamide") == "N -2-[4-x]propenamide"
    assert clean_name("47 1-Azidohexane") == "1-Azidohexane"
    assert clean_name("24 3-Phenylprop-2-yn-1-ol") == "3-Phenylprop-2-yn-1-ol"


def test_prose_is_not_mistaken_for_a_compound_name():
    from extract_literature_names import PROSE
    assert PROSE.search("The product was obtained following general procedure C using compound 23d")
    assert not PROSE.search("Tert -butyl 4-(2-aminoacetyl)piperazine-1-carboxylate")


def test_name_normalisation_keeps_the_substituent_verbatim():
    """7a and 7b differ only in regiochemistry and share a formula, so a formula check cannot tell
    them apart. The rewrite must therefore never touch the substituent text."""
    from extract_literature_names import normalise_name
    got = normalise_name("N -2-[4-[((2-Biphenyl)carbonyl)-1-piperazinyl]-2-oxoethyl]propenamide")
    assert got == "N-[2-[4-((2-Biphenyl)carbonyl)piperazin-1-yl]-2-oxoethyl]prop-2-enamide"
    assert "(2-Biphenyl)" in got
    other = normalise_name("N -2-[4-[((3-Biphenyl)carbonyl)-1-piperazinyl]-2-oxoethyl]propenamide")
    assert got != other, "the two regioisomers must not normalise to the same name"
    assert normalise_name("Tert -butyl piperazine-1-carboxylate") is None


def test_opsin_404_is_a_verdict_not_a_transient_failure():
    """EBI answers a name OPSIN cannot parse with HTTP 404. Reporting that as "unreachable" made 54
    final answers look retryable, and retrying them returned the same 54 failures."""
    import urllib.error

    import resolve_names_opsin as mod

    calls = []

    def fake(url, timeout=0):
        calls.append(url)
        raise urllib.error.HTTPError(url, 404, "Not Found", None, None)

    old = mod.urllib.request.urlopen
    mod.urllib.request.urlopen = fake
    try:
        payload, failure = mod.get("http://example.invalid/x.json")
    finally:
        mod.urllib.request.urlopen = old
    assert payload is None
    assert "404" in failure and "unreachable" not in failure
    assert len(calls) == 1, "a 404 must not be retried"
    assert failure not in mod.TRANSIENT


# --------------------------------------------------------------------------- stage guards

def test_a_one_fold_protocol_cannot_produce_a_verdict():
    """A clustered interval over one cluster collapses onto the point estimate, so it "excludes
    zero" for any non-zero difference. The temporal protocol yields exactly one fold here."""
    from run_discovery_models import MIN_FOLDS_FOR_VERDICT, report_expansion
    folds = pd.DataFrame({
        "protocol": ["temporal"] * 2, "fold": ["post_cut"] * 2, "model": ["rf"] * 2,
        "descriptor": ["morgan_r2_2048"] * 2, "arm": ["original", "expanded"],
        "auroc": [0.68, 0.74], "auprc": [0.6, 0.7], "p_at_10": [0.8, 1.0], "ef_5": [1.0, 1.2],
    })
    rep = report_expansion(folds)
    assert len(rep)
    assert MIN_FOLDS_FOR_VERDICT > 1
    assert rep.verdict.str.startswith("too few folds").all(), rep.verdict.tolist()


def test_a_difference_below_the_noise_floor_is_not_a_difference():
    """RF AUROCs here move by ~1e-3 on tie flips alone (docs/determinism_2026-11-11.md)."""
    from run_discovery_models import report_expansion
    rows = []
    for i, f in enumerate("abcde"):
        rows += [{"protocol": "publication-held-out", "fold": f, "model": "rf",
                  "descriptor": "morgan_r2_2048", "arm": a, "auroc": 0.70 + (0.004 if a == "expanded" else 0),
                  "auprc": 0.6, "p_at_10": 0.5, "ef_5": 1.0} for a in ("original", "expanded")]
    rep = report_expansion(pd.DataFrame(rows))
    au = rep[rep.metric == "auroc"].iloc[0]
    assert au.lo > 0, "the paired difference is consistently positive"
    assert au.verdict == "indistinguishable", "but 0.004 AUROC is below the noise floor"


def test_a_gate_that_excludes_nothing_is_vacuous_not_supported():
    """atom_pair at 0.2 and MACCS at 0.4 both sit below every molecule's similarity, so they admit
    all 688 and gate nothing. The first version of the rule called them "supported" because there
    was no below-cut stratum to contradict them."""
    from design_screening_framework import threshold_proposal
    curve = pd.DataFrame({
        "descriptor": ["atom_pair_2048"] * 6,
        "fold": ["f1", "f2", "f3"] * 2,
        "bin_lo": [0.2, 0.2, 0.2, 0.4, 0.4, 0.4],
        "bin_hi": [0.4, 0.4, 0.4, 0.6, 0.6, 0.6],
        "n": [50] * 6,
        "auroc": [0.8, 0.82, 0.78, 0.81, 0.79, 0.83],
    })
    prop = threshold_proposal(curve, "atom_pair_2048").set_index("threshold")
    assert prop.loc[0.2, "verdict"] == "vacuous"
    assert not prop.loc[0.2, "supported"]
    assert prop.loc[0.2, "n_below"] == 0


def test_a_gate_is_supported_only_when_below_the_cut_stops_ranking():
    from design_screening_framework import threshold_proposal
    folds = ["f1", "f2", "f3", "f4"]
    curve = pd.DataFrame({
        "descriptor": ["d"] * 8,
        "fold": folds * 2,
        "bin_lo": [0.2] * 4 + [0.6] * 4,
        "bin_hi": [0.6] * 4 + [1.0] * 4,
        "n": [40] * 8,
        # below the cut: squarely at chance. above it: clearly ranking.
        "auroc": [0.50, 0.48, 0.49, 0.47] + [0.85, 0.83, 0.87, 0.84],
    })
    prop = threshold_proposal(curve, "d").set_index("threshold")
    assert prop.loc[0.6, "verdict"] == "supported"
    assert prop.loc[0.6, "supported"]
