"""What chemistry does the discovery data add, and does the 0.4 Tanimoto floor mean anything?

Stage D2 (2026-11-25). Two questions, both about the molecules the discovery pull adds beyond the
committed 720.

**1. Are the new molecules usable?** A molecule outside the applicability domain is only
interesting if its label is trustworthy, so each new structure is characterised by endpoint,
exact-versus-censored, how many independent references back it, whether its own measurements
conflict, and whether it carries a recognised covalent warhead.

**2. Is a similarity threshold a guarantee?** The evaluation phase measured that every model ranks
TG2 molecules at chance below 0.4 nearest-neighbour Tanimoto on Morgan r=2, 2048 bits (paper
section 5.6), and `docs/candidates.md` used 0.4 as a screening gate. This recomputes the same
nearest-neighbour similarity under four different descriptors and reports how far the membership
of "inside the domain" moves between them. If the set of molecules called inside changes when the
fingerprint changes, the threshold is a property of the descriptor, not of the chemistry, and it
cannot be read as a guarantee of reliability.

CPU only. Writes results/discovery_domain.csv (per new structure) and
results/discovery_domain_summary.csv (the threshold comparison).

Usage: python scripts/analyse_discovery_domain.py [--threshold 0.4]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
RDLogger.DisableLog("rdApp.*")

from src.data import identity, tg2  # noqa: E402

STRUCTURES = "data/discovery/processed/tg2_discovery_v2_structures.csv"
MEAS = "data/discovery/processed/tg2_discovery_v2_measurements.csv"

# Covalent warheads this project's chemistry actually contains, plus the two new ones found in
# Stage D2. Each is a SMARTS, and a molecule can match more than one.
WARHEADS = {
    "acrylamide": "C=CC(=O)N",
    "alpha_beta_unsaturated_ester": "C=CC(=O)O[CH3,CH2]",
    "dihydroisoxazole": "C1CC(=NO1)[Br,Cl,I]",
    "chloroacetamide": "ClCC(=O)N",
    "keto_alkyne": "C#CC(=O)",
    "epoxide": "C1OC1",
    "vinyl_sulfone": "C=CS(=O)(=O)",
    "nitrile": "[CX2]#[NX1]",
}
# The four descriptors the domain is measured under.
def _fps():
    m2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    m3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
    ap = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
    return {
        "morgan_r2_2048": lambda mol: m2.GetFingerprint(mol),
        "morgan_r3_2048": lambda mol: m3.GetFingerprint(mol),
        "atom_pair_2048": lambda mol: ap.GetFingerprint(mol),
        "maccs_166": MACCSkeys.GenMACCSKeys,
    }


def mols(smiles_list):
    out = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        out.append(m)
    return out


def nn_similarity(query_mols, ref_mols, fp):
    ref = [fp(m) for m in ref_mols if m is not None]
    out = []
    for m in query_mols:
        if m is None:
            out.append(np.nan)
            continue
        out.append(max(DataStructs.BulkTanimotoSimilarity(fp(m), ref)))
    return np.array(out)


def main(threshold):
    s = pd.read_csv(STRUCTURES, low_memory=False)
    s = s[s.target == "tgm2"]
    meas = pd.read_csv(MEAS, low_memory=False)
    meas = meas[meas.target == "tgm2"]

    committed = tg2.combined("classification", blank_qualifier=tg2.policy_for("tg2v2"))
    recs = [identity.identify(x) for x in committed.smiles]
    ref_smiles = sorted({r["canonical"] for r in recs if r["canonical"]})
    print(f"committed reference set: {len(ref_smiles)} structures")

    new = s[~s.in_committed_720].copy()
    print(f"new human TG2 structures: {len(new)}")

    qm = mols(new.structure_smiles)
    rm = mols(ref_smiles)

    # --- question 2 first: the domain under four descriptors -----------------------------------
    sims, inside = {}, {}
    for name, fp in _fps().items():
        v = nn_similarity(qm, rm, fp)
        sims[name] = v
        inside[name] = v >= threshold
        new[f"nn_{name}"] = v
        print(f"  {name:<16} median NN {np.nanmedian(v):.3f}, "
              f"{int(np.nansum(v >= threshold))} of {len(v)} at or above {threshold}")

    base = "morgan_r2_2048"
    rows = []
    for name in sims:
        if name == base:
            continue
        a, b = inside[base], inside[name]
        agree = int((a == b).sum())
        rows.append({"descriptor": name, "threshold": threshold,
                     "inside_base": int(a.sum()), "inside_this": int(b.sum()),
                     "agree": agree, "disagree": len(a) - agree,
                     "spearman_vs_base": float(pd.Series(sims[base]).corr(
                         pd.Series(sims[name]), method="spearman"))})
    cmp_ = pd.DataFrame(rows)
    print("\n--- does 'inside the domain' survive a change of descriptor?")
    print(cmp_.to_string(index=False))

    # --- question 1: are the low-similarity molecules usable? ----------------------------------
    for label, pat in WARHEADS.items():
        q = Chem.MolFromSmarts(pat)
        new[f"wh_{label}"] = [bool(m and m.HasSubstructMatch(q)) for m in qm]
    new["covalent_warhead"] = new[[f"wh_{k}" for k in WARHEADS]].any(axis=1)
    new["scaffold"] = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m else None for m in qm]

    g = meas.groupby("structure_id")
    new = new.merge(pd.DataFrame({
        "n_references": g.reference.nunique(),
        "n_exact": g.apply(lambda d: int((~d.is_censored).sum()), include_groups=False),
        "endpoints_held": g.endpoint.agg(lambda x: "|".join(sorted(set(x)))),
    }).reset_index(), on="structure_id", how="left")

    low = new[new[f"nn_{base}"] < threshold]
    print(f"\n--- the {len(low)} new structures below {threshold} NN Tanimoto "
          f"(Morgan r2, the project's own gate)")
    print(f"  with at least one exact measurement:     "
          f"{int((low.n_exact.fillna(0) > 0).sum())}")
    print(f"  backed by two or more references:        {int((low.n_references >= 2).sum())}")
    print(f"  carrying a recognised covalent warhead:  {int(low.covalent_warhead.sum())}")
    print(f"  with an internal activity conflict:      "
          f"{int(low.has_conflict.fillna(False).sum())}")
    print(f"  distinct Murcko scaffolds:               {low.scaffold.nunique()}")
    ref_scaf = {MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in rm if m}
    print(f"  scaffolds not in the committed set:      "
          f"{len(set(low.scaffold.dropna()) - ref_scaf)}")
    print("\n  by endpoint (structures):")
    print(low.endpoints_held.fillna("none").value_counts().head(8).to_string())
    print("\n  by warhead:")
    for k in WARHEADS:
        n = int(low[f"wh_{k}"].sum())
        if n:
            print(f"    {k:<30} {n}")

    os.makedirs("results", exist_ok=True)
    keep = ["structure_id", "structure_smiles", "constitution_id", "stereo_tier", "scaffold",
            "n_measurements", "n_references", "n_exact", "endpoints_held", "sources",
            "has_conflict", "covalent_warhead"] + [f"nn_{k}" for k in sims] + \
           [f"wh_{k}" for k in WARHEADS]
    new[keep].to_csv("results/discovery_domain.csv", index=False)
    cmp_.to_csv("results/discovery_domain_summary.csv", index=False)
    print("\nwrote results/discovery_domain.csv and results/discovery_domain_summary.csv")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.4)
    a = ap.parse_args()
    sys.exit(main(a.threshold))
