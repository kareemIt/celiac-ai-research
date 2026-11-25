"""The curated discovery dataset, version 2: identity-resolved, endpoint-separated, raw preserved.

Stage D2 (2026-11-25). Version 1 answered "how much data is there". Version 2 answers the two
questions that have to be settled before anything is trained: **which rows are the same molecule**,
and **which rows are the same measurement**.

Identity is hierarchical and nothing is merged across levels (`src/data/identity.py`): a
constitution is the InChIKey's connectivity block, a structure is the full InChIKey, and each record
carries how much stereochemistry it actually states. An unspecified record is never treated as a
particular stereoisomer and two specified stereoisomers are never pooled.

Endpoints are kept apart. IC50, Ki, Kd, EC50, Kinact, KI and Kinact/KI are different quantities, so
they get different columns and are counted separately; the only normalisation applied is **within**
one endpoint, where a concentration in µM or mM is also expressed in nM so that values from one
endpoint can be counted and compared. Nothing is converted between endpoints and no endpoint is
relabelled as another.

Sources: the ChEMBL and BindingDB raw pulls, plus the typed PubChem extraction from
`scripts/extract_pubchem_potency.py` (which reads each assay's own documentation rather than
guessing a column).

Writes, under --out-dir (default data/discovery/processed):
  tg2_discovery_v2_measurements.csv   every measurement, raw values preserved, with identity and
                                      endpoint columns added and nothing dropped
  tg2_discovery_v2_structures.csv     one row per (target, structure): tier, sources, endpoints,
                                      and the activity-conflict flags
  tg2_discovery_v2_constitutions.csv  one row per (target, constitution): how its structures relate
  endpoints/<target>_<endpoint>.csv   one modelling table per target per endpoint, exact rows only
And, under results/: discovery_endpoints.csv, discovery_identity.csv -- the summary tables the
Stage D2 report quotes.

Usage: python scripts/build_discovery_v2.py [--out-dir DIR] [--version v2]
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from rdkit import RDLogger

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
RDLogger.DisableLog("rdApp.*")

from src.data import identity, tg2  # noqa: E402

RAW = "data/discovery/raw"
# Canonical endpoint names. The key is the uppercased source string; anything not here keeps its
# own name and is counted as "other", never folded into one of these.
ENDPOINT = {
    "IC50": "IC50", "KI": "Ki", "KD": "Kd", "EC50": "EC50", "AC50": "AC50",
    "KINACT": "Kinact", "KINACT/KI": "Kinact_KI", "KI_APP": "Ki",
    "K": "K_unspecified", "INHIBITION": "Inhibition", "ACTIVITY": "Activity",
    "RATIO": "Ratio", "POTENCY": "Potency", "KON": "kon", "KOFF": "koff",
}
# Concentration units, with the factor that takes them to nM. Applied only within one endpoint.
TO_NM = {"nM": 1.0, "uM": 1e3, "µM": 1e3, "μM": 1e3, "mM": 1e6, "M": 1e9, "pM": 1e-3,
         "nmol/L": 1.0, "umol/L": 1e3, "µmol/L": 1e3}
CENSORED = {">", "<", ">=", "<=", "~", ">>", "<<"}
BDB_PROTEIN = {"tgm1": "gamma-glutamyltransferase K", "tgm2": "gamma-glutamyltransferase 2",
               "tgm3": "gamma-glutamyltransferase E", "tgm6": "gamma-glutamyltransferase 6",
               "tgm7": "gamma-glutamyltransferase Z", "f13a1": "factor XIII A chain"}
COLS = ["source", "target", "smiles_raw", "endpoint_raw", "endpoint", "relation", "value", "unit",
        "value_nM", "is_censored", "reference", "source_id", "assay_description"]


def canon_endpoint(raw):
    return ENDPOINT.get(str(raw).strip().upper(), f"other:{str(raw).strip()}")


def frame(rows):
    return pd.DataFrame(rows) if isinstance(rows, list) else rows


def from_chembl():
    out = []
    for path in sorted(glob.glob(f"{RAW}/chembl/*_activities.csv")):
        target = os.path.basename(path).replace("_activities.csv", "")
        d = pd.read_csv(path, low_memory=False).dropna(subset=["canonical_smiles"])
        out.append(pd.DataFrame({
            "source": "chembl", "target": target, "smiles_raw": d.canonical_smiles,
            "endpoint_raw": d.standard_type, "relation": d.standard_relation,
            "value": d.standard_value, "unit": d.standard_units,
            "reference": d.document_chembl_id, "source_id": d.molecule_chembl_id,
            "assay_description": d.assay_description.astype(str).str.slice(0, 300)}))
    return pd.concat(out, ignore_index=True)


def from_bindingdb():
    out = []
    for path in sorted(glob.glob(f"{RAW}/bindingdb/*_affinities.csv")):
        target = os.path.basename(path).replace("_affinities.csv", "")
        d = pd.read_csv(path, low_memory=False)
        if not len(d):
            continue
        d = d[d["query"].str.contains(BDB_PROTEIN[target], case=False, na=False)]
        out.append(pd.DataFrame({
            "source": "bindingdb", "target": target, "smiles_raw": d.smile,
            "endpoint_raw": d.affinity_type, "relation": "=", "value": d.affinity, "unit": "nM",
            "reference": "PMID:" + d.pmid.astype("string").fillna(""),
            "source_id": "BDBM" + d.monomerid.astype("string"),
            "assay_description": d["query"]}))
    return pd.concat(out, ignore_index=True)


def from_pubchem():
    p = "data/discovery/processed/pubchem_measurements.csv"
    if not os.path.exists(p):
        print(f"  ({p} missing; run scripts/extract_pubchem_potency.py first)")
        return pd.DataFrame()
    d = pd.read_csv(p, low_memory=False)
    d = d[d.target_matches_gene.astype(str).str.lower().eq("true")]
    d = d.dropna(subset=["smiles_deposited"])
    return pd.DataFrame({
        "source": "pubchem", "target": d.gene, "smiles_raw": d.smiles_deposited,
        "endpoint_raw": d.endpoint_raw, "relation": d.relation, "value": d.value, "unit": d.unit,
        "reference": "AID:" + d.AID.astype(str), "source_id": "CID:" + d.CID.astype(
            "Int64").astype(str),
        "assay_description": d.assay_name.astype(str).str.slice(0, 300)})


def add_identity(m):
    """One identify() call per distinct raw SMILES, then joined on."""
    uniq = sorted(set(m.smiles_raw.dropna()))
    print(f"resolving identity for {len(uniq)} distinct raw SMILES", flush=True)
    rec = {s: identity.identify(s) for s in uniq}
    idf = pd.DataFrame([{"smiles_raw": s, **r} for s, r in rec.items()]).rename(columns={
        "canonical": "structure_smiles", "flat": "flat_smiles", "inchikey": "structure_id",
        "constitution": "constitution_id", "tier": "stereo_tier"})
    return m.merge(idf, on="smiles_raw", how="left")


def main(out_dir, version):
    m = pd.concat([from_chembl(), from_bindingdb(), from_pubchem()], ignore_index=True)
    m["endpoint"] = m.endpoint_raw.map(canon_endpoint)
    m["is_censored"] = m.relation.astype(str).str.strip().isin(CENSORED)
    factor = m.unit.map(TO_NM)
    m["value_nM"] = pd.to_numeric(m.value, errors="coerce") * factor
    m = add_identity(m)
    unparseable = int((m.stereo_tier == "unparseable").sum())

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(f"{out_dir}/endpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    mp = f"{out_dir}/tg2_discovery_{version}_measurements.csv"
    m[COLS + ["structure_smiles", "flat_smiles", "structure_id", "constitution_id",
              "stereo_tier", "n_centres", "n_assigned"]].to_csv(mp, index=False)
    print(f"wrote {mp}: {len(m)} measurements, {unparseable} unparseable structures")

    ok = m[m.structure_id.notna()]
    committed = committed_structures()

    # --- structures ----------------------------------------------------------------------------
    g = ok.groupby(["target", "structure_id"])
    s = pd.DataFrame({
        "structure_smiles": g.structure_smiles.first(),
        "flat_smiles": g.flat_smiles.first(),
        "constitution_id": g.constitution_id.first(),
        "stereo_tier": g.stereo_tier.first(),
        "n_measurements": g.size(),
        "sources": g.source.agg(lambda x: "|".join(sorted(set(x)))),
        "endpoints": g.endpoint.agg(lambda x: "|".join(sorted(set(x)))),
        "references": g.reference.nunique(),
    }).reset_index()
    s["in_committed_720"] = s.structure_id.isin(committed["structure"]) | \
        s.flat_smiles.isin(committed["flat"])
    s["duplicate_across_sources"] = s.sources.str.contains("|", regex=False)
    s = s.merge(conflicts(ok), on=["target", "structure_id"], how="left")
    sp = f"{out_dir}/tg2_discovery_{version}_structures.csv"
    s.to_csv(sp, index=False)
    print(f"wrote {sp}: {len(s)} (target, structure) rows")

    # --- constitutions -------------------------------------------------------------------------
    rows = []
    for (target, const), grp in s.groupby(["target", "constitution_id"]):
        rel = identity.relation(list(grp.stereo_tier), list(grp.structure_id))
        rows.append({"target": target, "constitution_id": const, "n_structures": len(grp),
                     "relation_in_group": rel,
                     "tiers": "|".join(sorted(set(grp.stereo_tier))),
                     "n_measurements": int(grp.n_measurements.sum()),
                     "sources": "|".join(sorted({x for v in grp.sources for x in v.split("|")})),
                     "in_committed_720": bool(grp.in_committed_720.any()),
                     "any_conflict": bool(grp.get("has_conflict", pd.Series(False)).any())})
    c = pd.DataFrame(rows)
    cp = f"{out_dir}/tg2_discovery_{version}_constitutions.csv"
    c.to_csv(cp, index=False)
    print(f"wrote {cp}: {len(c)} (target, constitution) rows")

    identity_summary(s, c)
    endpoint_tables(ok, s, out_dir, committed)
    return 0


def committed_structures():
    """The evaluation set, keyed both ways, so a discovery row can be matched to it at either
    level without merging anything."""
    d = tg2.combined("classification", blank_qualifier=tg2.policy_for("tg2v2"))
    recs = [identity.identify(x) for x in d.smiles]
    return {"structure": {r["inchikey"] for r in recs if r["inchikey"]},
            "flat": {r["flat"] for r in recs if r["flat"]},
            "constitution": {r["constitution"] for r in recs if r["constitution"]}}


def conflicts(ok):
    """Does one structure carry measurements that contradict each other?

    Two tests, per (target, structure, endpoint), and only on exact concentration values:
      * `spread_log10` -- the log10 range of the values. Replicate disagreement above one log is
        what docs/data.md flags on the evaluation set.
      * `crosses_1uM` -- the values straddle the 1 µM potency cut this project uses, so the same
        structure would be labelled both potent and not potent.
    """
    d = ok[(~ok.is_censored) & ok.value_nM.notna() & ok.value_nM.gt(0)]
    g = d.groupby(["target", "structure_id", "endpoint"]).value_nM
    t = pd.DataFrame({"lo": g.min(), "hi": g.max(), "n": g.size()}).reset_index()
    t["spread_log10"] = np.log10(t.hi / t.lo)
    t["crosses_1uM"] = (t.lo < 1000) & (t.hi >= 1000)
    agg = t.groupby(["target", "structure_id"]).agg(
        max_spread_log10=("spread_log10", "max"),
        endpoints_with_replicates=("n", lambda s: int((s > 1).sum())),
        crosses_potency_cut=("crosses_1uM", "any")).reset_index()
    agg["has_conflict"] = (agg.max_spread_log10 > 1) | agg.crosses_potency_cut
    return agg


def identity_summary(s, c):
    out = []
    for target in sorted(s.target.unique()):
        ss, cc = s[s.target == target], c[c.target == target]
        row = {"target": target, "structures": len(ss), "constitutions": len(cc),
               "measurements": int(ss.n_measurements.sum()),
               "new_vs_720": int((~ss.in_committed_720).sum()),
               "duplicate_across_sources": int(ss.duplicate_across_sources.sum()),
               "with_conflict": int(ss.has_conflict.fillna(False).sum())}
        for tier in identity.TIERS:
            row[f"tier_{tier}"] = int((ss.stereo_tier == tier).sum())
        for rel in ("single", "identical", "stereo_refinement", "genuine_stereoisomers", "mixed"):
            row[f"rel_{rel}"] = int((cc.relation_in_group == rel).sum())
        out.append(row)
    t = pd.DataFrame(out)
    t.to_csv("results/discovery_identity.csv", index=False)
    print("\n--- identity, per target")
    cols = ["target", "measurements", "structures", "constitutions", "new_vs_720",
            "tier_fully_specified", "tier_unspecified", "tier_partially_specified",
            "tier_achiral", "rel_stereo_refinement", "rel_genuine_stereoisomers",
            "duplicate_across_sources", "with_conflict"]
    print(t[cols].to_string(index=False))
    print("wrote results/discovery_identity.csv")


def endpoint_tables(ok, s, out_dir, committed):
    """One modelling table per (target, endpoint), plus the summary the report quotes."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    def scaffold(smi):
        mol = Chem.MolFromSmiles(smi)
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if mol else None

    rows = []
    for (target, ep), d in ok.groupby(["target", "endpoint"]):
        exact = d[(~d.is_censored) & d.value.notna()]
        conc = exact[exact.value_nM.notna()]
        cens = d[d.is_censored & d.value.notna()]
        structures = d.structure_id.nunique()
        new = d[~d.structure_id.isin(committed["structure"])
                & ~d.flat_smiles.isin(committed["flat"])].structure_id.nunique()
        scaf = {scaffold(x) for x in d.structure_smiles.dropna().unique()}
        scaf.discard(None)
        rec = {"target": target, "endpoint": ep, "measurements": len(d),
               "structures": structures, "constitutions": d.constitution_id.nunique(),
               "exact": len(exact), "exact_structures": exact.structure_id.nunique(),
               "censored": len(cens), "censored_structures": cens.structure_id.nunique(),
               "in_nM_after_conversion": len(conc),
               "units": "|".join(sorted(set(d.unit.dropna().astype(str)))[:6]),
               "sources": "|".join(sorted(set(d.source))),
               "references": d.reference.nunique(),
               "scaffolds": len(scaf), "new_structures_vs_720": new}
        rows.append(rec)
        if len(conc) and structures >= 10:
            # One row per structure: the median of its exact values, with provenance. Median, not
            # mean, for the same reason docs/data.md gives: one bad replicate must not move it.
            g = conc.groupby(["structure_id"])
            tab = pd.DataFrame({
                "structure_smiles": g.structure_smiles.first(),
                "flat_smiles": g.flat_smiles.first(),
                "constitution_id": g.constitution_id.first(),
                "stereo_tier": g.stereo_tier.first(),
                "value_nM_median": g.value_nM.median(),
                "value_nM_min": g.value_nM.min(), "value_nM_max": g.value_nM.max(),
                "n_measurements": g.size(), "n_references": g.reference.nunique(),
                "sources": g.source.agg(lambda x: "|".join(sorted(set(x)))),
            }).reset_index()
            tab["p_value"] = 9 - np.log10(tab.value_nM_median)
            tab["in_committed_720"] = tab.structure_id.isin(committed["structure"]) | \
                tab.flat_smiles.isin(committed["flat"])
            tab.to_csv(f"{out_dir}/endpoints/{target}_{ep}.csv".replace("/", "_").replace(
                "data_discovery_processed_endpoints_", "data/discovery/processed/endpoints/"),
                index=False)
    t = pd.DataFrame(rows).sort_values(["target", "measurements"], ascending=[True, False])
    t.to_csv("results/discovery_endpoints.csv", index=False)
    print("\n--- endpoints, human TG2 only")
    h = t[t.target == "tgm2"]
    print(h[["endpoint", "measurements", "structures", "constitutions", "exact_structures",
             "censored_structures", "scaffolds", "new_structures_vs_720", "references",
             "units"]].to_string(index=False))
    print("\nwrote results/discovery_endpoints.csv and per-endpoint tables under "
          f"{out_dir}/endpoints/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/discovery/processed")
    ap.add_argument("--version", default="v2")
    a = ap.parse_args()
    sys.exit(main(a.out_dir, a.version))
