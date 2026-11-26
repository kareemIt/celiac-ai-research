"""The reconciled master discovery dataset: the union of the committed 720 and the discovery pull.

Stage D3, workstream A. Builds one measurement-level table and one (structure, endpoint) label
table over the **union of 1,057 human-TG2 structures**, keeping the 214 committed structures the
live databases do not return rather than dropping them to make the sources agree.

What this script decides, following `docs/discovery_d3_prespec_2026-11-25.md` section 2:

  * **endpoints stay apart** -- one label row per (structure, endpoint). The kinetic endpoints
    (Kinact, Ratio, K_unspecified) carry no nM-convertible value and are never pooled with the
    concentration endpoints. No endpoint is converted into another.
  * **assay family is recorded per measurement** (`src/data/assay.py`), so "same endpoint" is never
    mistaken for "same measurement".
  * **conflicts are resolved by assay separation first.** Most of the 33 flagged structures are not
    contradictions: they are one paper reporting a recombinant-enzyme IC50 and a cell IC50 for the
    same compound. Separating the families dissolves the conflict without inventing a number. What
    survives -- more than a log of spread, still straddling the 1 uM cut, inside one cell-free
    family -- is excluded from the *label* and kept in the table with its reason.
  * **cell-based measurements never carry the potency label.** They are retained as annotation.
  * **the 214 original-only structures are audited, not assumed.** They come from the PubChem half
    of the committed set, which records a CID and a value but no assay and no reference, so they
    cannot be assigned a publication fold or assay-matched. The audit reports what is recoverable
    per structure, and the eligibility flags encode the consequence.

Nothing here is a model and nothing here is tuned. Writes:

    data/discovery/processed/tg2_master_measurements.csv   one row per measurement, assay-typed
    data/discovery/processed/tg2_master_labels.csv         one row per (structure, endpoint)
    results/discovery_master_summary.csv                   the counts this stage reports
    results/discovery_conflicts_resolved.csv               the 33, and what happened to each
    results/discovery_original_only_audit.csv              the 214, and what provenance exists

Usage: python scripts/build_discovery_master.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data import assay, chembl, identity, tg2  # noqa: E402

DISC = "data/discovery/processed/tg2_discovery_v2_measurements.csv"
OUT_MEAS = "data/discovery/processed/tg2_master_measurements.csv"
OUT_LABELS = "data/discovery/processed/tg2_master_labels.csv"
POTENCY_CUT_NM = 1000.0
CONFLICT_SPREAD_LOG = 1.0

# Endpoints whose value is a concentration in nM and so can carry the 1 uM potency label. The rest
# are rates or rate ratios; they get a label of nan and are kept for their own tasks.
NM_ENDPOINTS = ("IC50", "Ki", "Kd")


def committed_measurements():
    """The committed 720 as measurement rows, with whatever provenance each half actually has.

    The PubChem half (Wichka & Lai) records CID, Type, Value and a qualifier -- no assay identifier,
    no assay description, no document. That absence is the finding the 214-structure audit reports,
    so it is represented honestly as `unspecified` rather than back-filled from anywhere.
    """
    p = tg2.load_raw()
    p = p[(p.Type == "IC50") & p.Value.gt(0)].copy()
    rows_p = pd.DataFrame({
        "origin": "committed_pubchem",
        "source": "pubchem_export",
        "target": "tgm2",
        "endpoint": "IC50",
        "relation": p.Acqual.fillna("="),
        "value_nM": p.Value * 1000.0,            # the export is in uM
        "is_censored": p.Acqual.eq(">"),
        "reference": None,
        "source_id": "CID:" + p.CID.astype(str),
        "assay_description": None,
        "smiles": p.smiles,
    })

    c = chembl._usable(chembl.load_raw()).copy()
    rows_c = pd.DataFrame({
        "origin": "committed_chembl",
        "source": "chembl",
        "target": "tgm2",
        "endpoint": "IC50",
        "relation": c.standard_relation.fillna("="),
        "value_nM": c.standard_value,
        "is_censored": c.standard_relation.eq(">"),
        "reference": c.document_chembl_id,
        "source_id": c.molecule_chembl_id,
        "assay_description": c.assay_description,
        "smiles": c.smiles,
    })
    return pd.concat([rows_p, rows_c], ignore_index=True)


def discovery_measurements():
    d = pd.read_csv(DISC, low_memory=False)
    d = d[d.target.notna()].copy()
    return pd.DataFrame({
        "origin": "discovery",
        "source": d.source,
        "target": d.target,
        "endpoint": d.endpoint,
        "relation": d.relation,
        "value_nM": d.value_nM,
        "value_raw": d.value,
        "unit": d.unit,
        "is_censored": d.is_censored.fillna(False).astype(bool),
        "reference": d.reference,
        "source_id": d.source_id,
        "assay_description": d.assay_description,
        "smiles": d.structure_smiles.fillna(d.smiles_raw),
        "structure_id": d.structure_id,
        "constitution_id": d.constitution_id,
        "stereo_tier": d.stereo_tier,
    })


def resolve_identity(df):
    """Fill structure_id / constitution_id / stereo_tier for rows that lack them (the committed
    half), using the one identity definition the whole project shares."""
    need = df.structure_id.isna() if "structure_id" in df else pd.Series(True, index=df.index)
    cache = {}
    for col in ("structure_id", "constitution_id", "stereo_tier"):
        if col not in df:
            df[col] = None
    for i, smi in df.loc[need, "smiles"].items():
        if smi not in cache:
            cache[smi] = identity.identify(smi) if isinstance(smi, str) else None
        got = cache[smi]
        if got and got["tier"] != "unparseable":
            df.at[i, "structure_id"] = got["inchikey"]
            df.at[i, "constitution_id"] = got["constitution"]
            df.at[i, "stereo_tier"] = got["tier"]
    return df.dropna(subset=["structure_id"])


def label_one(group):
    """The potency label for one (structure, endpoint), under the prespecified conflict policy.

    Returns (label, log-median value, n used, family used, reason-excluded).
    """
    exact = group[~group.is_censored & group.value_nM.notna() & group.value_nM.gt(0)]
    if not len(exact):
        # A '>' bound at or above the cut still proves "not potent"; a bound below it proves nothing.
        cens = group[group.is_censored & group.value_nM.ge(POTENCY_CUT_NM)]
        if len(cens):
            # The family is whatever those bounds were measured in -- not a sentinel. Writing a
            # marker like "censored_bound" here once made 19 provenance-free rows read as
            # assay-matched, because the eligibility test only asks whether the family is named.
            return 0, np.nan, len(cens), cens.assay_family.mode().iat[0], "censored_bound_only"
        return np.nan, np.nan, 0, None, "no_usable_value"

    # Step 1: assay separation. Cell-based values are a different quantity and never label.
    free = exact[[assay.is_cell_free(f) for f in exact.assay_family]]
    if not len(free):
        unspec = exact[exact.assay_family == assay.UNSPECIFIED]
        if not len(unspec):
            return np.nan, np.nan, 0, None, "cell_based_only"
        # Step 4: an unspecified value is used only when no named-family value exists.
        free, fam = unspec, assay.UNSPECIFIED
    else:
        # Prefer the family contributing most values; ties go to the alphabetically first so the
        # choice is a property of the data, not of row order.
        counts = free.assay_family.value_counts()
        fam = sorted(counts[counts == counts.max()].index)[0]
        free = free[free.assay_family == fam]

    logs = np.log10(free.value_nM.to_numpy())
    spread = float(logs.max() - logs.min())
    straddles = bool((free.value_nM < POTENCY_CUT_NM).any() and (free.value_nM >= POTENCY_CUT_NM).any())
    # Step 3: irreducible conflict -- excluded from the label, kept in the table.
    if spread > CONFLICT_SPREAD_LOG and straddles:
        return np.nan, float(np.median(logs)), len(free), fam, "irreducible_conflict"
    # Step 2: median of log10, the aggregation the committed set already uses.
    med = float(np.median(logs))
    return int(10 ** med < POTENCY_CUT_NM), med, len(free), fam, None


def build():
    m = pd.concat([committed_measurements(), discovery_measurements()], ignore_index=True)
    m = resolve_identity(m)
    m["assay_family"] = [assay.family(d) for d in m.assay_description]
    m["is_cell_free"] = [assay.is_cell_free(f) for f in m.assay_family]

    tg2m = m[m.target == "tgm2"]
    rows = []
    for (sid, ep), g in tg2m.groupby(["structure_id", "endpoint"], sort=True):
        y, logv, n_used, fam, reason = (label_one(g) if ep in NM_ENDPOINTS
                                        else (np.nan, np.nan, 0, None, "non_nm_endpoint"))
        origins = set(g.origin)
        refs = sorted(set(g.reference.dropna().astype(str)))
        rows.append({
            "structure_id": sid,
            "endpoint": ep,
            "smiles": g.smiles.dropna().iat[0] if g.smiles.notna().any() else None,
            "constitution_id": g.constitution_id.iat[0],
            "stereo_tier": g.stereo_tier.iat[0],
            "n_measurements": len(g),
            "n_exact": int((~g.is_censored & g.value_nM.notna()).sum()),
            "n_censored": int(g.is_censored.sum()),
            "assay_families": "|".join(sorted(set(g.assay_family))),
            "n_assay_families": g.assay_family.nunique(),
            "has_cell_based": bool((g.assay_family == "cell_based").any()),
            "sources": "|".join(sorted(set(g.source))),
            "origins": "|".join(sorted(origins)),
            "references": "|".join(refs),
            "n_references": len(refs),
            "in_committed_720": any(o.startswith("committed") for o in origins),
            "in_discovery": "discovery" in origins,
            "y": y,
            "log10_value_nM": logv,
            "n_values_used": n_used,
            "label_assay_family": fam,
            "label_note": reason,
        })
    labels = pd.DataFrame(rows)
    return m, labels


def eligibility(labels):
    """Per (structure, endpoint), which protocols this row may enter.

    The asymmetry is prespecified (section 2.4): a row with no reference cannot join a publication
    fold -- it would silently land in whichever fold the code defaults to -- and a row with no named
    assay family cannot be assay-matched, so it is barred from all selectivity work. Encoding this
    as data rather than as a filter inside each script means every later count can be traced to one
    rule.
    """
    labelled = labels.y.notna()
    labels["eligible_classification"] = labelled
    labels["eligible_regression"] = labelled & labels.log10_value_nM.notna() & labels.n_exact.gt(0)
    labels["eligible_publication_split"] = labelled & labels.n_references.gt(0)
    labels["eligible_assay_matched"] = labels.label_assay_family.notna() & labels.label_assay_family.ne(
        assay.UNSPECIFIED)
    return labels


def audit_original_only(m, labels):
    """The 214 committed structures the live databases do not return: what provenance exists."""
    disc = set(m.loc[(m.origin == "discovery") & (m.target == "tgm2"), "structure_id"])
    comm = set(m.loc[m.origin.str.startswith("committed"), "structure_id"])
    only = sorted(comm - disc)
    sub = labels[labels.structure_id.isin(only) & (labels.endpoint == "IC50")].copy()
    rows = m[m.structure_id.isin(only) & m.origin.str.startswith("committed")]
    by = rows.groupby("structure_id")
    prov = pd.DataFrame({
        "committed_half": by.origin.agg(lambda s: "|".join(sorted(set(s)))),
        "identifiers": by.source_id.agg(lambda s: "|".join(sorted(set(s.dropna().astype(str))))[:80]),
        "reference_recoverable": by.reference.agg(lambda s: s.notna().any()),
        "assay_recoverable": by.assay_family.agg(lambda s: (s != assay.UNSPECIFIED).any()),
    }).reset_index()
    return sub.merge(prov, on="structure_id", how="left")


def main():
    m, labels = build()
    labels = eligibility(labels)

    comm = set(m.loc[m.origin.str.startswith("committed"), "structure_id"])
    disc = set(m.loc[(m.origin == "discovery") & (m.target == "tgm2"), "structure_id"])

    # The committed *measurement* pool is wider than the committed *labelled* set: a few structures
    # have an IC50 row that the committed label policy does not turn into a label. Both numbers are
    # printed, because calling the measurement pool "the 720" is how a count drifts.
    policy = tg2.combined("classification", blank_qualifier=tg2.policy_for("tg2v2"))
    labelled_720 = {identity.identify(s)["inchikey"] for s in policy.smiles}

    print("## identity reconciliation, human TG2")
    print(f"  committed labelled set (the 720) {len(labelled_720)}")
    print(f"  committed measurement pool       {len(comm)}"
          f"   (+{len(comm - labelled_720)} with an IC50 row but no label under the committed policy)")
    print(f"  committed structures            {len(comm)}")
    print(f"  discovery structures            {len(disc)}")
    print(f"  shared                          {len(comm & disc)}")
    print(f"  committed-only (the 214)        {len(comm - disc)}")
    print(f"  discovery-only                  {len(disc - comm)}")
    print(f"  UNION                           {len(comm | disc)}")
    assert len(comm | disc) == 1057, f"union is {len(comm | disc)}, Stage D2 reported 1057"
    assert len(comm - disc) == 214, f"committed-only is {len(comm - disc)}, Stage D2 reported 214"

    print("\n## labels per endpoint (human TG2)")
    g = labels.groupby("endpoint").agg(
        structures=("structure_id", "nunique"),
        labelled=("y", lambda s: int(s.notna().sum())),
        potent=("y", lambda s: int(s.fillna(0).sum())),
        with_reference=("eligible_publication_split", "sum"),
        assay_matched=("eligible_assay_matched", "sum"),
        regression_usable=("eligible_regression", "sum"))
    print(g.to_string())

    print("\n## what happened to the flagged conflicts")
    ic = labels[labels.endpoint == "IC50"]
    multi = ic[ic.n_assay_families.gt(1)]
    print(f"  IC50 structures with >1 assay family   {len(multi)}")
    print(f"  of those, one family is cell-based     {int(multi.has_cell_based.sum())}")
    print("  label notes (a note is not always an exclusion -- a censored bound still labels):")
    for k, v in ic.label_note.value_counts(dropna=True).items():
        kept = int(ic.loc[ic.label_note.eq(k), "y"].notna().sum())
        print(f"    {k:26s} {v:4d}  (labelled anyway: {kept})")
    conflicts = ic[ic.label_note.eq("irreducible_conflict")]
    print(f"  IRREDUCIBLE conflicts after assay separation: {len(conflicts)}")

    aud = audit_original_only(m, labels)
    print(f"\n## the 214 committed-only structures")
    print(f"  with an IC50 label                 {int(aud.y.notna().sum())} of {len(aud)}")
    print(f"  a reference is recoverable         {int(aud.reference_recoverable.fillna(False).sum())}")
    print(f"  a named assay is recoverable       {int(aud.assay_recoverable.fillna(False).sum())}")
    print(f"  eligible for publication splits    {int(aud.eligible_publication_split.sum())}")
    print(f"  eligible for assay-matched work    {int(aud.eligible_assay_matched.sum())}")
    print(f"  committed halves represented       {sorted(set(aud.committed_half.dropna()))}")

    os.makedirs("results", exist_ok=True)
    m.to_csv(OUT_MEAS, index=False)
    labels.to_csv(OUT_LABELS, index=False)
    conflicts.to_csv("results/discovery_conflicts_resolved.csv", index=False)
    aud.to_csv("results/discovery_original_only_audit.csv", index=False)
    summary = pd.DataFrame([
        {"quantity": "committed structures", "count": len(comm)},
        {"quantity": "discovery structures", "count": len(disc)},
        {"quantity": "shared", "count": len(comm & disc)},
        {"quantity": "committed-only", "count": len(comm - disc)},
        {"quantity": "union", "count": len(comm | disc)},
        {"quantity": "IC50 labelled", "count": int(ic.y.notna().sum())},
        {"quantity": "IC50 labelled and potent", "count": int(ic.y.fillna(0).sum())},
        {"quantity": "IC50 irreducible conflicts", "count": len(conflicts)},
        {"quantity": "IC50 eligible for publication split", "count": int(ic.eligible_publication_split.sum())},
        {"quantity": "IC50 eligible for assay-matched work", "count": int(ic.eligible_assay_matched.sum())},
        {"quantity": "measurement rows", "count": len(m)},
    ])
    summary.to_csv("results/discovery_master_summary.csv", index=False)
    print(f"\nwrote {OUT_MEAS}, {OUT_LABELS} and 3 files in results/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
