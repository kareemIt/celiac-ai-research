"""What else could find a candidate, and does our own data actually support it?

Stage D3 showed the supervised classifier cannot rank novel inhibitors: under publication-held-out
evaluation no model's top-of-list precision beat its class prior, and on the patent set -- the one
genuinely independent test -- nothing ranked better than random. That is a reason to ask what else
is available, not a reason to keep tuning the same model.

This measures the data each alternative would need, from the data we have. It deliberately does not
implement the strategies: the question at this stage is which of them our dataset could support at
all, and three of the six fail that test before any code is written.

  1. **Ligand-based similarity screening** -- needs potent anchors and a similarity measure whose
     relationship to potency has been checked. Both are measurable here.
  2. **Matched molecular pairs** -- needs pairs differing by one substituent with both potencies
     measured in a comparable assay. Counted by single-bond fragmentation.
  3. **Experimentally supported SAR** -- needs congeneric series large enough to read a trend from.
  4. **Pharmacophore screening** -- needs a set of aligned potent actives sharing a scaffold.
  5. **Structure-based screening for covalent inhibitors** -- needs a TG2 structure in the active
     conformation with the catalytic Cys277 resolved. Reported as a requirement, not run.
  6. **Transfer learning** -- needs a large external bioactivity corpus. Reported as a
     requirement, with the size of our own data for scale.

Writes results/strategy_comparison.csv and results/strategy_mmp_pairs.csv.

Usage: python scripts/compare_discovery_strategies.py
"""
import argparse
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from src.data import chem  # noqa: E402

RDLogger.DisableLog("rdApp.*")
LABELS = "data/discovery/processed/tg2_master_labels.csv"
DESCRIPTOR = "atom_pair_2048"
POTENT_NM = 100.0      # a screening anchor should be genuinely potent, not merely sub-micromolar
CLIFF_LOG = 1.0


def load_regression():
    d = pd.read_csv(LABELS, low_memory=False)
    d = d[(d.endpoint == "IC50") & d.eligible_regression & d.log10_value_nM.notna()].copy()
    d["smiles"] = d.smiles.map(chem.canonical)
    d = d.dropna(subset=["smiles"]).drop_duplicates("structure_id")
    d["scaffold"] = [MurckoScaffold.MurckoScaffoldSmiles(s) if Chem.MolFromSmiles(s) else None
                     for s in d.smiles]
    return d.reset_index(drop=True)


def fragment(smiles):
    """(core, substituent) for every single acyclic bond cut -- the standard MMP index.

    One cut only: it finds single-substituent changes, which is what a medicinal chemist actually
    makes, and keeps the combinatorics linear. Ring bonds are not cut, because breaking a ring is
    not a matched pair.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    out = []
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        if bond.GetBeginAtom().GetDegree() == 1 and bond.GetEndAtom().GetDegree() == 1:
            continue
        try:
            frags = Chem.FragmentOnBonds(mol, [bond.GetIdx()], addDummies=True)
            pieces = Chem.GetMolFrags(frags, asMols=True, sanitizeFrags=False)
        except Exception:
            continue
        if len(pieces) != 2:
            continue
        a, b = sorted(pieces, key=lambda m: -m.GetNumHeavyAtoms())
        try:
            out.append((Chem.MolToSmiles(a), Chem.MolToSmiles(b)))
        except Exception:
            continue
    return out


def heldout_similarity_signal(d, fps):
    """Does 'similar to a known potent compound' predict potency *across publications*?

    Anchors come only from other publications, so a compound is never scored against its own
    paper's analogues. This is the number that says whether similarity screening would find
    anything the training set does not already contain; the in-sample version cannot.
    """
    from src.data import protocols
    from src.evaluation import metrics

    w = d.copy()
    w["primary_reference"] = w.references.fillna("").str.split("|").str[0].replace("", np.nan)
    w = protocols.assign(w, min_fold=5)
    per_fold = []
    for fold, tr, te in protocols.folds(w, "pub_fold"):
        anchors = [fps[i] for i in tr
                   if fps[i] is not None and w.log10_value_nM[i] <= np.log10(POTENT_NM)]
        if len(anchors) < 5 or len(te) < 8:
            continue
        s, y = [], []
        for i in te:
            if fps[i] is None:
                continue
            s.append(max(DataStructs.BulkTanimotoSimilarity(fps[i], anchors)))
            y.append(w.log10_value_nM[i])
        if len(s) >= 8 and len(set(s)) > 1:
            per_fold.append(spearmanr(s, y)[0])
    if not per_fold:
        return {"rho": np.nan, "lo": np.nan, "hi": np.nan, "folds": 0}
    pt, lo, hi, n, _ = metrics.cluster_ci(np.array(per_fold),
                                          np.arange(len(per_fold)).astype(str))
    return {"rho": pt, "lo": lo, "hi": hi, "folds": n}


def matched_pairs(d, min_core_atoms=8):
    """Pairs sharing a core and differing in one substituent, with both potencies measured."""
    index = defaultdict(list)
    for i, row in d.iterrows():
        for core, sub in fragment(row.smiles):
            m = Chem.MolFromSmiles(core, sanitize=False)
            if m is None or m.GetNumHeavyAtoms() < min_core_atoms:
                continue
            index[core].append((i, sub))
    rows = []
    for core, members in index.items():
        if len(members) < 2:
            continue
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                i, sub_i = members[x]
                j, sub_j = members[y]
                if sub_i == sub_j or i == j:
                    continue
                rows.append({
                    "core": core, "i": d.structure_id[i], "j": d.structure_id[j],
                    "sub_i": sub_i, "sub_j": sub_j,
                    "transformation": f"{sub_i}>>{sub_j}",
                    "delta_log": float(d.log10_value_nM[i] - d.log10_value_nM[j]),
                    "same_assay_family": bool(d.label_assay_family[i] == d.label_assay_family[j]
                                              and isinstance(d.label_assay_family[i], str)),
                    "same_reference": bool(d.references[i] == d.references[j]),
                })
    return pd.DataFrame(rows).drop_duplicates(subset=["i", "j", "transformation"])


def main(_):
    os.makedirs("results", exist_ok=True)
    d = load_regression()
    print(f"## base: {len(d)} structures with an exact IC50, "
          f"{d.scaffold.nunique()} Murcko scaffolds")

    rows = []
    # ---- 1. ligand-based similarity screening ------------------------------------------------
    potent = d[d.log10_value_nM <= np.log10(POTENT_NM)]
    fps = chem.bitvects(d.smiles.tolist(), DESCRIPTOR)
    pot_fps = [fps[i] for i in potent.index if fps[i] is not None]
    # Does similarity to a potent anchor track potency at all? The premise of the whole strategy.
    sims, ys = [], []
    for i in d.index:
        if fps[i] is None:
            continue
        others = [f for k, f in zip(potent.index, [fps[k] for k in potent.index])
                  if f is not None and k != i]
        if not others:
            continue
        sims.append(max(DataStructs.BulkTanimotoSimilarity(fps[i], others)))
        ys.append(d.log10_value_nM[i])
    rho, pv = spearmanr(sims, ys) if len(sims) > 10 else (np.nan, np.nan)
    held = heldout_similarity_signal(d, fps)
    print(f"\n## 1. ligand-based similarity screening")
    print(f"  potent anchors (IC50 <= {POTENT_NM:.0f} nM): {len(potent)} over "
          f"{potent.scaffold.nunique()} scaffolds")
    print(f"  in-sample  Spearman(max similarity to a potent anchor, log IC50) = "
          f"{rho:+.3f} (p={pv:.2g})")
    # The in-sample number is circular and must not be quoted on its own. Potent compounds arrive
    # in analogue series, so a potent molecule is near other potent molecules by construction;
    # that measures clustering in the dataset, not whether similarity finds anything new. The
    # honest version draws its anchors only from other publications.
    print(f"  publication-held-out Spearman = {held['rho']:+.3f} "
          f"[{held['lo']:+.3f}, {held['hi']:+.3f}] over {held['folds']} folds")
    print(f"  -> negative means 'closer to a known potent compound = more potent'. The in-sample "
          f"figure is inflated by analogue series and is reported only to show the gap.")
    rows.append({"strategy": "ligand-based similarity", "data_available": len(potent),
                 "unit": "potent anchors", "key_statistic": round(float(held["rho"]), 3),
                 "statistic_name": "publication-held-out Spearman(sim to anchor, log IC50)",
                 "supported_by_our_data": bool(not np.isnan(held["hi"]) and held["hi"] < 0)})

    # ---- 2. matched molecular pairs ------------------------------------------------------------
    print(f"\n## 2. matched molecular pair analysis")
    mmp = matched_pairs(d)
    if len(mmp):
        clean = mmp[mmp.same_assay_family]
        tcounts = clean.transformation.value_counts()
        repeated = tcounts[tcounts >= 3]
        cliffs = clean[clean.delta_log.abs() >= CLIFF_LOG]
        mmp.to_csv("results/strategy_mmp_pairs.csv", index=False)
        print(f"  matched pairs found {len(mmp)}, of which same assay family {len(clean)}")
        print(f"  distinct transformations {clean.transformation.nunique()}, "
              f"seen 3+ times {len(repeated)}")
        print(f"  pairs that are activity cliffs (>= {CLIFF_LOG:.0f} log): {len(cliffs)}")
        print(f"  median |delta log| {clean.delta_log.abs().median():.2f}")
        rows.append({"strategy": "matched molecular pairs", "data_available": len(clean),
                     "unit": "same-assay matched pairs",
                     "key_statistic": int(len(repeated)),
                     "statistic_name": "transformations with 3+ examples",
                     "supported_by_our_data": bool(len(repeated) >= 10)})
    else:
        print("  none found")
        rows.append({"strategy": "matched molecular pairs", "data_available": 0,
                     "unit": "same-assay matched pairs", "key_statistic": 0,
                     "statistic_name": "transformations with 3+ examples",
                     "supported_by_our_data": False})

    # ---- 3. experimentally supported SAR -------------------------------------------------------
    print(f"\n## 3. experimentally supported SAR (congeneric series)")
    series = d.groupby("scaffold").agg(n=("structure_id", "size"),
                                       rng=("log10_value_nM", lambda s: s.max() - s.min()),
                                       refs=("references", "nunique"))
    big = series[(series.n >= 5) & (series.rng >= 1.0)]
    print(f"  scaffolds with >=5 measured members and >=1 log of spread: {len(big)}")
    print(f"  they cover {int(big.n.sum())} structures "
          f"({big.n.sum() / len(d):.1%} of the measured set)")
    if len(big):
        print(f"  largest: {int(big.n.max())} members, {big.rng.max():.2f} log spread")
    rows.append({"strategy": "experimental SAR series", "data_available": int(big.n.sum()),
                 "unit": "structures in readable series", "key_statistic": len(big),
                 "statistic_name": "series with 5+ members and 1+ log spread",
                 "supported_by_our_data": bool(len(big) >= 5)})

    # ---- 4. pharmacophore ----------------------------------------------------------------------
    print(f"\n## 4. pharmacophore screening")
    pot_scaf = potent.groupby("scaffold").size().sort_values(ascending=False)
    usable = pot_scaf[pot_scaf >= 5]
    print(f"  potent compounds {len(potent)} over {len(pot_scaf)} scaffolds; "
          f"scaffolds with >=5 potent members: {len(usable)}")
    print(f"  largest potent scaffold family: {int(pot_scaf.iloc[0]) if len(pot_scaf) else 0}")
    rows.append({"strategy": "pharmacophore", "data_available": int(usable.sum()) if len(usable) else 0,
                 "unit": "potent compounds in a shared-scaffold family",
                 "key_statistic": len(usable), "statistic_name": "scaffolds with 5+ potent members",
                 "supported_by_our_data": bool(len(usable) >= 3)})

    # ---- 5 and 6: requirements we cannot meet from this dataset --------------------------------
    print(f"\n## 5. structure-based screening for covalent inhibitors")
    print(f"  needs a TG2 structure in the open/active conformation with Cys277 resolved, plus "
          f"covalent docking. Not in this repository and not downloadable within this stage's")
    print(f"  budget; TG2's open form (e.g. PDB 2Q3Z) is known, so this is a resourcing question")
    print(f"  rather than a data gap -- the one strategy whose blocker is not our dataset.")
    rows.append({"strategy": "structure-based covalent docking", "data_available": 0,
                 "unit": "protein structures in repo", "key_statistic": np.nan,
                 "statistic_name": "needs TG2 open-form structure + covalent docking",
                 "supported_by_our_data": False})

    print(f"\n## 6. transfer learning from a larger bioactivity corpus")
    print(f"  our entire labelled TG2 set is {len(d)} structures. A pretrained molecular encoder "
          f"is trained on 10^6-10^8 molecules;")
    print(f"  the project already tried this direction with Qwen and found no advantage over the "
          f"fingerprint baselines (docs/qwen_performance_gap_2026-11-17.md).")
    rows.append({"strategy": "transfer learning", "data_available": len(d),
                 "unit": "labelled structures available to fine-tune on",
                 "key_statistic": np.nan,
                 "statistic_name": "prior attempt found no advantage over baselines",
                 "supported_by_our_data": False})

    out = pd.DataFrame(rows)
    out.to_csv("results/strategy_comparison.csv", index=False)
    print("\n## summary")
    print(out[["strategy", "data_available", "unit", "statistic_name", "key_statistic",
               "supported_by_our_data"]].to_string(index=False))
    print("\nwrote results/strategy_comparison.csv")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    a = ap.parse_args()
    sys.exit(main(a))
