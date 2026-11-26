"""Stage D3 workstream D: the evidence for the Ki decision, computed before any Ki data is spent.

The reserved prospective set is the only data in this project that has never informed a model, a
threshold or a selection decision. For IC50 that costs almost nothing -- 10 of 478 structures are
reserved. For Ki it is the whole endpoint: **188 of 233 exact Ki structures are reserved**, because
the Ki data *is* what the discovery pull added. So "reserve it" and "train on it" are mutually
exclusive, and the choice has to be made in writing first.

This script computes the four things that decision turns on, and takes no decision itself:

  1. **Cross-endpoint contamination.** Within-endpoint grouping does not protect the reserved set.
     A constitution reserved as a Ki measurement may also appear as a Kinact or a rate-ratio
     record, and training on those endpoints would then leak into the reserved Ki evaluation. This
     is measured across every endpoint, not just Ki.
  2. **What is left to train on.** The non-reserved Ki pool, its class balance at the 1 uM cut, and
     how many publications it spans.
  3. **Whether that pool can support an experiment at all**, judged by whether any protocol yields
     two or more folds with both classes present.
  4. **What a frozen replacement protocol would look like** if it cannot -- publication-grouped over
     the whole Ki set, with the fold assignment written to disk so it is fixed before use.

Writes results/discovery_d3_ki_audit.csv and, with --freeze, results/discovery_d3_ki_protocol.csv.

Usage: python scripts/audit_ki_protocol.py [--freeze]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data import chem, identity, protocols, tg2  # noqa: E402

LABELS = "data/discovery/processed/tg2_master_labels.csv"
MEAS = "data/discovery/processed/tg2_master_measurements.csv"
YEARS = "data/discovery/processed/reference_years.csv"


def load_ki():
    d = pd.read_csv(LABELS, low_memory=False)
    d = d[(d.endpoint == "Ki") & d.eligible_classification].copy()
    d["primary_reference"] = d.references.fillna("").str.split("|").str[0].replace("", np.nan)
    d["smiles"] = d.smiles.map(chem.canonical)
    d = d.dropna(subset=["smiles"])
    committed = {identity.identify(s)["inchikey"]
                 for s in tg2.combined("classification",
                                       blank_qualifier=tg2.policy_for("tg2v2")).smiles}
    d["in_committed"] = d.structure_id.isin(committed)
    d["reserved"] = ~d.in_committed
    years = (pd.read_csv(YEARS) if os.path.exists(YEARS)
             else pd.DataFrame(columns=["reference", "year"]))
    d = chem.canonical_order(d, by="smiles").reset_index(drop=True)
    return protocols.assign(d, years=dict(zip(years.reference, years.year)))


def main(freeze, min_fold):
    os.makedirs("results", exist_ok=True)
    d = load_ki()
    m = pd.read_csv(MEAS, low_memory=False)
    res = d[d.reserved]
    pool = d[~d.reserved]

    print("## 1. the Ki set, and how much of it is reserved")
    print(f"  Ki structures with a label at the 1 uM cut   {len(d)}")
    print(f"  reserved (not in the committed labelled set) {len(res)}")
    print(f"  available to train on                        {len(pool)}")
    print(f"  class balance, whole Ki set                  "
          f"{int(d.y.sum())} potent / {int((1 - d.y).sum())} not")
    print(f"  class balance, trainable pool                "
          f"{int(pool.y.sum())} potent / {int((1 - pool.y).sum())} not")

    print("\n## 2. cross-endpoint contamination of the reserved Ki set")
    tg2m = m[m.target == "tgm2"]
    reserved_consts = set(res.constitution_id.dropna())
    other = tg2m[tg2m.endpoint.ne("Ki") & tg2m.constitution_id.isin(reserved_consts)]
    by_ep = other.groupby("endpoint").constitution_id.nunique().sort_values(ascending=False)
    print(f"  reserved Ki constitutions: {len(reserved_consts)}")
    print(f"  of those, also measured under another endpoint: "
          f"{other.constitution_id.nunique()}")
    print("  by the endpoint that would leak them:")
    for ep, n in by_ep.items():
        print(f"    {ep:20s} {n}")
    ic50_consts = set(tg2m.loc[tg2m.endpoint.eq("IC50"), "constitution_id"].dropna())
    print(f"  reserved Ki constitutions that also have an IC50: "
          f"{len(reserved_consts & ic50_consts)}")

    # Demonstrated rather than asserted: this is the exclusion a future kinetics model has to
    # apply, so it is run here against the real kinetic rows and the cost is printed. The Ki
    # decision document names `protocols.reserve` as the enforcement point; this is that call.
    kinetic = tg2m[tg2m.endpoint.isin(["Kinact", "Ratio", "K_unspecified"])]
    kept, dropped = protocols.reserve(kinetic, res.constitution_id)
    print(f"  cost of enforcing it: protocols.reserve drops {dropped} of {len(kinetic)} kinetic "
          f"rows ({kept.constitution_id.nunique()} constitutions left of "
          f"{kinetic.constitution_id.nunique()})")
    print("  -> an IC50 model can be trained and the reserved Ki set stays clean; a Kinact or")
    print("     rate-ratio model cannot, unless those constitutions are excluded from it too.")

    print("\n## 3. can the remaining Ki data support an experiment?")
    rows = []
    verdicts = {}
    for col, pname in (("pub_fold", "publication-held-out"), ("scaffold_fold", "scaffold-held-out"),
                       ("temporal_fold", "temporal")):
        for scope, frame in (("trainable pool only", pool), ("whole Ki set", d)):
            usable = frame[frame[col].notna()]
            good = [f for f, g in usable.groupby(col) if g.y.nunique() == 2 and len(g) >= min_fold]
            rows.append({"protocol": pname, "scope": scope, "structures": len(usable),
                         "folds": usable[col].nunique(),
                         "folds_with_both_classes": len(good),
                         "smallest_fold": int(usable[col].value_counts().min()) if len(usable) else 0,
                         "viable": len(good) >= 2})
            verdicts[(pname, scope)] = len(good) >= 2
    audit = pd.DataFrame(rows)
    print(audit.to_string(index=False))

    pool_viable = any(v for (p, s), v in verdicts.items() if s == "trainable pool only")
    whole_viable = any(v for (p, s), v in verdicts.items() if s == "whole Ki set")
    print(f"\n  the trainable pool alone supports an experiment: {pool_viable}")
    print(f"  the whole Ki set would support one:                {whole_viable}")
    if not pool_viable:
        print("\n  => The 45-structure pool cannot support a Ki training experiment: no protocol")
        print("     yields two folds that both contain both classes. Spending the reserved set is")
        print("     the only way to train on Ki, and that is a decision for the user, not this")
        print("     script. A frozen replacement protocol is proposed with --freeze.")
    audit.to_csv("results/discovery_d3_ki_audit.csv", index=False)

    if freeze:
        # A frozen protocol: the fold assignment is written once, before any model sees it, so a
        # later run cannot reshuffle until the numbers look better. This is not a prospective
        # experiment and the report must not call it one.
        out = d[["structure_id", "smiles", "constitution_id", "y", "log10_value_nM",
                 "primary_reference", "references", "in_committed", "reserved", "pub_fold",
                 "scaffold_fold", "const_scaffold", "year"]].copy()
        out["frozen_on"] = "2026-11-25"
        out["protocol"] = "publication-grouped, constitution-held, frozen before use"
        leaks = protocols.check_no_leakage(out, "pub_fold")
        assert not leaks, f"{len(leaks)} constitutions straddle a publication fold"
        out.to_csv("results/discovery_d3_ki_protocol.csv", index=False)
        print(f"\n  froze a publication-grouped Ki protocol over all {len(out)} structures: "
              f"{out.pub_fold.nunique()} folds, 0 constitutions crossing a boundary")
        print("  results/discovery_d3_ki_protocol.csv -- NOT consumed by any model in this stage")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true",
                    help="write the proposed frozen Ki protocol (does not train anything)")
    ap.add_argument("--min-fold", type=int, default=5)
    a = ap.parse_args()
    sys.exit(main(a.freeze, a.min_fold))
