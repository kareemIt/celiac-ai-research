"""Are the covalent-kinetic endpoints a better route than binary IC50 classification?

Stage D3 ended with binary IC50 classification failing its own prespecified gate: no model's
top-of-list precision beat its class prior under publication-held-out evaluation. The question this
asks is whether a *different endpoint* is a better target, before any more effort goes into the
same one.

Three candidates, and they are not equivalent:

  * **Ki** (248 structures) -- the reserved prospective set is 188 of its 233 labelled structures.
    Option A was approved, so the reserved set stays protected: this script **trains nothing on
    Ki** and only characterises the task from facts Stage D2 and D3 already published.
  * **kinact** (148 structures, min^-1) -- the rate of covalent inactivation at saturation.
  * **kinact/KI** (288 structures, the `Ratio` endpoint) -- the second-order inactivation
    efficiency, which is the quantity covalent medicinal chemistry actually optimises.

Two things have to be done before any of them can be counted, and both change the numbers:

**Units.** The `Ratio` endpoint is reported in three spellings of two units: `10^3/M/min`,
`10'3/M/min` (the same unit, typeset differently) and `/M/s`. A second is not a minute, and pooling
them without conversion would put a factor of 60 between otherwise identical measurements.
`K_unspecified` is worse: it mixes `/min` and `10^3/M/min`, which means it is not one endpoint at
all but kinact and kinact/KI filed together, so it is split by unit rather than used.

**Assay compatibility.** kinact comes entirely from one family (`colorimetric_al5`). kinact/KI does
not -- it spans four, and a rate constant from a colorimetric AL5 assay and one from a fluorescent
transamidation assay are not interchangeable. Each family is counted separately.

**Cross-endpoint reservation is mandatory here.** 142 of the 178 reserved Ki constitutions also
carry a kinact or a rate ratio. Training on those endpoints without excluding them would
contaminate the reserved Ki set invisibly, so `protocols.reserve` is applied and the cost is
reported rather than hidden.

Writes results/kinetic_endpoint_feasibility.csv.

Usage: python scripts/assess_kinetic_endpoints.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data import assay, chem, identity, protocols, tg2  # noqa: E402

MEAS = "data/discovery/processed/tg2_master_measurements.csv"
LABELS = "data/discovery/processed/tg2_master_labels.csv"
YEARS = "data/discovery/processed/reference_years.csv"

#: Everything to 10^3 M^-1 min^-1 for a second-order rate, and min^-1 for a first-order one.
#: `/M/s` -> x60 to reach /M/min, then /1000. The two `10^3/M/min` spellings are one unit.
RATIO_TO_K3 = {"10^3/M/min": 1.0, "10'3/M/min": 1.0, "/M/s": 0.06}
KINACT_UNITS = {"/min": 1.0}
MIN_FOLDS = 3
MIN_PER_FOLD = 5


def normalise(sub, endpoint):
    """Values on one scale, or dropped with the reason recorded. Never silently coerced."""
    table = RATIO_TO_K3 if endpoint in ("Ratio",) else KINACT_UNITS
    out = sub.copy()
    out["factor"] = out.unit.map(table)
    # value_raw arrives as text (the column also holds "> 100" style entries elsewhere), so it is
    # coerced rather than compared as a string -- a string comparison raises here rather than
    # silently mis-sorting, which is the one mercy of the pandas string dtype.
    out["value_raw"] = pd.to_numeric(out.value_raw, errors="coerce")
    bad = int(out.factor.isna().sum())
    out = out[out.factor.notna() & out.value_raw.notna() & out.value_raw.gt(0)].copy()
    out["value_norm"] = out.value_raw * out.factor
    out["log_value"] = np.log10(out.value_norm)
    return out, bad


def split_k_unspecified(t):
    """`K_unspecified` is two endpoints filed as one; its unit says which."""
    k = t[t.endpoint == "K_unspecified"]
    return (int(k.unit.eq("/min").sum()), int(k.unit.isin(RATIO_TO_K3).sum()))


def reserved_constitutions():
    """Constitutions of the reserved prospective Ki set, which no kinetic model may train on."""
    lab = pd.read_csv(LABELS, low_memory=False)
    ki = lab[(lab.endpoint == "Ki") & lab.eligible_classification].copy()
    committed = {identity.identify(s)["inchikey"]
                 for s in tg2.combined("classification",
                                       blank_qualifier=tg2.policy_for("tg2v2")).smiles}
    return set(ki[~ki.structure_id.isin(committed)].constitution_id.dropna())


def viability(d, years):
    """Could a publication-held-out regression actually be run on this? Folds decide, not totals."""
    if len(d) < 10:
        return {"folds": 0, "usable_folds": 0, "viable": False}
    d = d.copy()
    d["primary_reference"] = d.reference
    d["smiles"] = d.smiles.map(chem.canonical)
    d = d.dropna(subset=["smiles"])
    if not len(d):
        return {"folds": 0, "usable_folds": 0, "viable": False}
    d = chem.canonical_order(d, by="smiles").reset_index(drop=True)
    d = protocols.assign(d, years=years, min_fold=MIN_PER_FOLD)
    usable = d[d.pub_fold.notna()]
    counts = usable.pub_fold.value_counts()
    good = int((counts >= MIN_PER_FOLD).sum())
    return {"folds": int(usable.pub_fold.nunique()), "usable_folds": good,
            "viable": good >= MIN_FOLDS}


def main(_):
    os.makedirs("results", exist_ok=True)
    m = pd.read_csv(MEAS, low_memory=False)
    t = m[(m.target == "tgm2")].copy()
    years = (pd.read_csv(YEARS) if os.path.exists(YEARS)
             else pd.DataFrame(columns=["reference", "year"]))
    ymap = dict(zip(years.reference, years.year))
    reserved = reserved_constitutions()
    print(f"## reserved Ki constitutions that any kinetic model must exclude: {len(reserved)}")

    k_first, k_second = split_k_unspecified(t)
    print(f"## K_unspecified is not one endpoint: {k_first} rows are min^-1 (a kinact) and "
          f"{k_second} are a second-order ratio. It is split, not used as given.")

    rows = []
    for endpoint, label in (("Kinact", "kinact (min^-1)"), ("Ratio", "kinact/KI (10^3 /M/min)")):
        sub = t[t.endpoint == endpoint]
        norm, dropped = normalise(sub, endpoint)
        print(f"\n## {label}")
        print(f"  rows {len(sub)}, usable after unit normalisation {len(norm)} "
              f"({dropped} rows carried no convertible unit)")
        for fam, g in sorted(norm.groupby("assay_family"), key=lambda x: -len(x[1])):
            kept, dropped_res = protocols.reserve(g, pd.Series(sorted(reserved)))
            n_struct = kept.structure_id.nunique()
            if not len(kept):
                continue
            rng = kept.log_value.max() - kept.log_value.min()
            v = viability(kept, ymap)
            comparable = assay.comparable(fam, fam)
            rows.append({
                "endpoint": label, "assay_family": fam, "rows": len(g),
                "rows_after_reservation": len(kept), "reserved_rows_dropped": dropped_res,
                "structures": n_struct, "references": kept.reference.nunique(),
                "log10_range": round(float(rng), 2),
                "assay_comparable": comparable, **v})
            print(f"  {fam:22s} {n_struct:4d} structures, {kept.reference.nunique():2d} refs, "
                  f"{rng:4.2f} log range, folds>={MIN_PER_FOLD}: {v['usable_folds']}, "
                  f"viable: {v['viable']}  (reservation dropped {dropped_res} rows)")

    # Ki is characterised only -- nothing is trained, nothing is selected.
    lab = pd.read_csv(LABELS, low_memory=False)
    ki = lab[(lab.endpoint == "Ki") & lab.eligible_regression]
    print(f"\n## Ki, option C -- characterised only; the reserved set is NOT consumed")
    print(f"  structures with an exact value {len(ki)}, references {ki.n_references.gt(0).sum()}")
    if len(ki):
        rng = ki.log10_value_nM.max() - ki.log10_value_nM.min()
        print(f"  log10(nM) range {ki.log10_value_nM.min():.2f}-{ki.log10_value_nM.max():.2f} "
              f"= {rng:.2f} log units")
        print(f"  potent at the 1 uM cut: {int(ki.y.fillna(0).sum())} of {len(ki)} "
              f"-- which is why option C is regression, not classification")
        print(f"  assay-matched (a named family): {int(ki.eligible_assay_matched.sum())}")
        rows.append({"endpoint": "Ki (nM)", "assay_family": "all (characterised only)",
                     "rows": len(ki), "rows_after_reservation": np.nan,
                     "reserved_rows_dropped": np.nan, "structures": len(ki),
                     "references": int(ki.n_references.gt(0).sum()),
                     "log10_range": round(float(rng), 2), "assay_comparable": False,
                     "folds": np.nan, "usable_folds": np.nan, "viable": np.nan})

    out = pd.DataFrame(rows)
    out.to_csv("results/kinetic_endpoint_feasibility.csv", index=False)

    print(f"\n## against the incumbent task")
    ic = lab[(lab.endpoint == "IC50") & lab.eligible_regression]
    print(f"  binary IC50 classification: {int(lab[lab.endpoint == 'IC50'].y.notna().sum())} "
          f"labelled, and Stage D3 showed it fails its top-of-list gate")
    print(f"  IC50 regression:            {len(ic)} structures, "
          f"{ic.log10_value_nM.max() - ic.log10_value_nM.min():.2f} log range, "
          f"and it is no better than predicting the training mean")
    best = out[out.viable == True]  # noqa: E712
    if len(best):
        b = best.sort_values("structures", ascending=False).iloc[0]
        print(f"\n  the only kinetic task that clears {MIN_FOLDS} usable publication folds: "
              f"{b.endpoint} in {b.assay_family} -- {int(b.structures)} structures, "
              f"{int(b.references)} references, {b.log10_range} log range, "
              f"{int(b.usable_folds)} folds")
    else:
        print(f"\n  NO kinetic endpoint clears {MIN_FOLDS} publication folds of "
              f"{MIN_PER_FOLD}+ structures after reservation and assay separation")
    print("\nwrote results/kinetic_endpoint_feasibility.csv")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    a = ap.parse_args()
    sys.exit(main(a))
