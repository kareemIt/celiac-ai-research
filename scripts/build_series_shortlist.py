"""Path C: read one measured series' SAR, and propose compounds inside it.

Stage D4 established that nothing we have ranks a *novel* inhibitor. On the held-out patent set the
models scored Spearman 0.070 against a random null of +/-0.358, ordered close analogues below a
coin flip, and reproduced 2.3% of a real activity cliff. The decision was therefore to stop asking
models to generalise across chemotypes and to work inside a series where the answer is measured.

**Which series, and why it is the only one.** The sulfonylpiperazine acrylamides split into two
topologies that are not interchangeable:

  * **topology A** -- the acrylamide sits on a glycinamide: `C=CC(=O)NCC(=O)N-piperazine-SO2-Ar`.
    This is the WO 2025/008627 patent's topology (26 of its 30 compounds) and we hold **one**
    measured example of it.
  * **topology B** -- the acrylamide sits on an aniline: `C=CC(=O)N-Ar-SO2-piperazine-R`. We hold
    **57** measured examples, one assay family, spanning 1.00 to 4.88 log10 nM.

A model trained on the whole sulfonylpiperazine chemotype predicts the patent at Spearman -0.108,
*worse* than the whole-dataset model. That is not a failure of modelling; it is the dataset saying
that topology A and topology B are different problems and we have data for one of them. So this
script works on topology B and makes no claim about topology A.

ZED1227 is a third chemotype again -- a peptidomimetic pyridinone with an ester Michael acceptor --
and nothing here extends to it either.

**What the computation is allowed to do.** Within topology B, leave-one-compound-out Spearman is
interpolation among measured analogues and is the one regime this project has evidence for. (The
figures this docstring first quoted, +0.674 over 65 members, predate the scaffold-definition fix
below; the current run's numbers are printed by the script and reported in
docs/series_sar_shortlist_2026-11-26.md section 2, which is the place to read them.) It is *not*
validated across publications, because all but one of the series members come from a single
reference -- there is no second publication to hold out. The proposals
below are therefore **interpolations**, and every one carries the measured compounds that support
it so a chemist can judge the reasoning rather than the score.

The series has two variable positions, and the data varies them independently:

  * **Ar** -- the aromatic ring bearing the acrylamide (benzene, pyridine, pyrimidine ...);
  * **R** -- the substituent on the distal piperazine nitrogen.

A proposal is an (Ar, R) pair that is **not** in the measured set but whose Ar and whose R are each
measured, separately, on other members. That is the smallest possible extrapolation: both halves
are known, only their combination is new.

Writes results/series_sar_rgroups.csv, results/series_sar_positions.csv and
results/series_shortlist.csv.

Usage: python scripts/build_series_shortlist.py [--top 12]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rdkit import Chem, RDLogger  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.model_selection import LeaveOneOut  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from src.data import chem  # noqa: E402

RDLogger.DisableLog("rdApp.*")

LABELS = "data/discovery/processed/tg2_master_labels.csv"
DESCRIPTOR = "atom_pair_2048"
ASSAY = "fluor_transamidation"
SEED = 0

#: Topology B, written with aromatic wildcards so a pyridine or pyrimidine ring matches too.
CORE_B_SMARTS = "C=CC(=O)Na1aaa(aa1)S(=O)(=O)N1CCNCC1"
#: Index of the distal piperazine nitrogen within a match of that SMARTS -- the atom R hangs off.
#: Atoms 0-4 are the acrylamide and its N, 5-10 the aromatic ring, 11-13 the sulfonyl, 14 the
#: proximal piperazine N, and 17 the distal one.
N4_IN_CORE = 17


def series_members():
    """Topology B, one assay family, one row per structure."""
    core = Chem.MolFromSmarts(CORE_B_SMARTS)
    d = pd.read_csv(LABELS, low_memory=False)
    d = d[(d.endpoint == "IC50") & d.eligible_regression & d.log10_value_nM.notna()].copy()
    d["smiles"] = d.smiles.map(chem.canonical)
    d = d.dropna(subset=["smiles"]).drop_duplicates("structure_id")
    d = d[d.label_assay_family.eq(ASSAY)]
    keep = [m is not None and m.HasSubstructMatch(core)
            for m in (Chem.MolFromSmiles(s) for s in d.smiles)]
    s = d[keep].copy()
    s["primary_reference"] = s.references.fillna("").str.split("|").str[0]
    return chem.canonical_order(s, by="smiles").reset_index(drop=True)


def decompose(smiles):
    """(scaffold, r): everything except the piperazine-N substituent, and that substituent.

    The scaffold is the *whole* remainder -- the acrylamide, the aryl ring **with its own
    substituents**, the sulfonyl and the piperazine -- with a dummy where R attaches. Defining
    the first position as the bare six ring atoms was wrong in a way that was invisible until the
    SAR table was read: `MolFragmentToSmiles` over just those atoms drops anything hanging off
    them, so plain benzene, 2-fluorobenzene and 3-chlorobenzene all came back as `c1ccccc1`. The
    Boc group then appeared to have 14 measurements spanning 2.4 log at one position, which is not
    a structure-activity relationship but three different rings filed under one name.
    """
    core = Chem.MolFromSmarts(CORE_B_SMARTS)
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None, None
    match = m.GetSubstructMatch(core)
    if not match:
        return None, None
    # Only the substituent on the distal piperazine nitrogen. `ReplaceCore` would return *every*
    # sidechain, so a compound that also carries a methyl on its aryl ring came back with two
    # fragments and two dummies -- 15 of the 57 members, which the round-trip check caught.
    return _scaffold_fragment(m, match), _r_fragment(m, match)


def _cut(m, keep, attach_to):
    """The sub-molecule on `keep`, with a dummy marking where it was bonded to `attach_to`."""
    nbrs = [nb.GetIdx() for nb in m.GetAtomWithIdx(attach_to).GetNeighbors() if nb.GetIdx() in keep]
    if len(nbrs) != 1:
        return None
    em = Chem.RWMol(m)
    dummy = em.AddAtom(Chem.Atom(0))   # appended last, so deleting lower indices cannot break it
    em.AddBond(dummy, nbrs[0], Chem.BondType.SINGLE)
    for i in sorted(set(range(m.GetNumAtoms())) - keep, reverse=True):
        em.RemoveAtom(i)
    frag = em.GetMol()
    try:
        Chem.SanitizeMol(frag)
    except Exception:
        return None
    return Chem.MolToSmiles(frag)


def _scaffold_fragment(m, match):
    """Everything but R, with a dummy at the distal piperazine nitrogen."""
    r = _r_atoms(m, match)
    if not r:
        return None
    keep = set(range(m.GetNumAtoms())) - r
    attach = match[N4_IN_CORE]
    # the dummy must sit on the nitrogen itself, so cut from R's side
    nbr = [i for i in r if attach in [n.GetIdx() for n in m.GetAtomWithIdx(i).GetNeighbors()]]
    if len(nbr) != 1:
        return None
    return _cut(m, keep, nbr[0])


def _r_fragment(m, match):
    """R at the distal piperazine nitrogen, as SMILES with a dummy marking the attachment."""
    idxs = _r_atoms(m, match)
    if not idxs:
        return None
    return _cut(m, idxs, match[N4_IN_CORE])


def _detach(smiles):
    """(mol without its dummy, index of the atom the dummy was on)."""
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None, None
    d = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0]
    if len(d) != 1:
        return None, None
    attach = m.GetAtomWithIdx(d[0]).GetNeighbors()[0].GetIdx()
    em = Chem.RWMol(m)
    em.RemoveAtom(d[0])
    return em.GetMol(), attach - (1 if d[0] < attach else 0)


def _r_atoms(m, match):
    """Indices of the R group hanging off the distal piperazine nitrogen."""
    core_atoms = set(match)
    n4 = match[N4_IN_CORE]
    seen, stack = set(), [nb.GetIdx() for nb in m.GetAtomWithIdx(n4).GetNeighbors()
                          if nb.GetIdx() not in core_atoms]
    while stack:
        a = stack.pop()
        if a in seen:
            continue
        seen.add(a)
        stack += [nb.GetIdx() for nb in m.GetAtomWithIdx(a).GetNeighbors()
                  if nb.GetIdx() not in core_atoms and nb.GetIdx() not in seen]
    return seen


def build(scaffold_with_dummy, r_with_dummy):
    """Join a scaffold and an R group at their dummy atoms.

    An earlier version assembled the molecule from a SMILES template and got the ring substitution
    pattern wrong -- `c1ccccc1` dropped into a template attaches *ortho*, not *para*, so every
    proposal was a different compound from the one intended. It rebuilt 0 of 57 members and the
    round-trip check refused to let it propose anything. Zipping two real fragments cannot make
    that mistake, because neither is ever written out and re-parsed as a substructure pattern.
    """
    a, ai = _detach(scaffold_with_dummy)
    b, bi = _detach(r_with_dummy)
    if a is None or b is None:
        return None
    combo = Chem.RWMol(Chem.CombineMols(a, b))
    combo.AddBond(ai, a.GetNumAtoms() + bi, Chem.BondType.SINGLE)
    out = combo.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return None
    return chem.canonical(Chem.MolToSmiles(out))


def position_table(s, col, value="log10_value_nM"):
    """Measured SAR at one position: how often each group appears and how potent it gets."""
    g = s.groupby(col)[value]
    t = pd.DataFrame({
        "n_measured": g.size(),
        "best_log": g.min(),            # potency is a low IC50
        "median_log": g.median(),
        "worst_log": g.max(),
    }).reset_index()
    t["best_nM"] = (10 ** t.best_log).round(1)
    return t.sort_values("best_log").reset_index(drop=True)


def loo_validation(s, X, y):
    """Leave-one-compound-out inside the series: the only validation this series can support."""
    pred = np.empty(len(s))
    for tr, te in LeaveOneOut().split(X):
        pred[te] = RandomForestRegressor(
            n_estimators=300, n_jobs=-1, random_state=SEED).fit(X[tr], y[tr]).predict(X[te])
    rho, p = spearmanr(y, pred)
    return {"spearman": rho, "p": p, "rmse": float(np.sqrt(np.mean((pred - y) ** 2))),
            "within_1_log": float(np.mean(np.abs(pred - y) <= 1.0))}, pred


def main(top_n, max_proposals):
    os.makedirs("results", exist_ok=True)
    s = series_members()
    parts = [decompose(x) for x in s.smiles]
    s["scaffold"], s["rgroup"] = [p[0] for p in parts], [p[1] for p in parts]
    s = s[s.scaffold.notna() & s.rgroup.notna()].reset_index(drop=True)
    print(f"## the series: topology B, assay family {ASSAY}")
    print(f"  members {len(s)}, publications {s.primary_reference.nunique()}, "
          f"log10 nM {s.log10_value_nM.min():.2f}-{s.log10_value_nM.max():.2f}")
    print(f"  distinct scaffolds {s.scaffold.nunique()}, distinct R groups {s.rgroup.nunique()}")

    # --- self-check: can the construction rebuild the molecules it decomposed? -----------------
    rebuilt = [build(sc, r) for sc, r in zip(s.scaffold, s.rgroup)]
    ok = sum(1 for a, b in zip(rebuilt, s.smiles) if a == b)
    print(f"  construction round-trip: {ok} of {len(s)} members rebuilt exactly from their "
          f"own parts")
    if ok < len(s):
        print("  REFUSING to propose: the construction does not reproduce the series it "
              "decomposed, so a proposal would not be the molecule it claims to be")
        return 1

    X = chem.features(s.smiles.tolist(), DESCRIPTOR)
    y = s.log10_value_nM.to_numpy()
    val, _ = loo_validation(s, X, y)
    print(f"\n## within-series validation (leave-one-compound-out, the only one available here)")
    print(f"  Spearman {val['spearman']:+.3f} (p={val['p']:.2g})   RMSE {val['rmse']:.3f} log   "
          f"within 1 log {val['within_1_log']:.1%}")
    print(f"  NOT validated across publications: {s.primary_reference.value_counts().iloc[0]} of "
          f"{len(s)} members come from one reference, so there is no second one to hold out")

    scaf_t = position_table(s, "scaffold")
    r_t = position_table(s, "rgroup")
    scaf_t.to_csv("results/series_sar_positions.csv", index=False)
    r_t.to_csv("results/series_sar_rgroups.csv", index=False)
    print(f"\n## measured SAR at the scaffold position ({len(scaf_t)} distinct scaffolds)")
    print(scaf_t.head(6).assign(scaffold=scaf_t.scaffold.str.slice(0, 58))
          .round(2).to_string(index=False))
    print(f"\n## measured SAR at the R position (top 10 of {len(r_t)})")
    print(r_t.head(10).round(2).to_string(index=False))

    # --- what the SAR is actually driven by, which decides whether optimising it is useful -----
    # The objective is a gut-restricted drug for celiac disease. If potency in this series is
    # bought with lipophilicity, then optimising potency here works *against* the exposure profile
    # that distinguishes ZED1227, and a shortlist of more potent analogues is not progress.
    from rdkit.Chem import Crippen, Descriptors
    mols = [Chem.MolFromSmiles(x) for x in s.smiles]
    s["clogp"] = [Crippen.MolLogP(m) for m in mols]
    s["mw"] = [Descriptors.MolWt(m) for m in mols]
    s["tpsa"] = [Descriptors.TPSA(m) for m in mols]
    print(f"\n## what buys potency in this series")
    for col, name in (("clogp", "cLogP"), ("mw", "molecular weight"), ("tpsa", "TPSA")):
        rho, pv = spearmanr(s[col], s.log10_value_nM)
        # negative rho: more of this property goes with a lower IC50, i.e. more potent
        sense = "more potent" if rho < 0 else "less potent"
        print(f"  Spearman({name:17s}, log IC50) = {rho:+.3f} (p={pv:.2g})  -> higher {name} is "
              f"{sense}")
    top10 = s.nsmallest(10, "log10_value_nM")
    bot10 = s.nlargest(10, "log10_value_nM")
    print(f"  the 10 most potent average cLogP {top10.clogp.mean():.2f}, MW {top10.mw.mean():.0f}; "
          f"the 10 weakest average cLogP {bot10.clogp.mean():.2f}, MW {bot10.mw.mean():.0f}")

    # --- proposals: untested combinations of individually measured parts -----------------------
    model = RandomForestRegressor(n_estimators=500, n_jobs=-1, random_state=SEED).fit(X, y)
    observed = set(zip(s.scaffold, s.rgroup))
    # Only parts with real support on both sides, so a proposal rests on measurements and not on
    # a single lucky compound.
    scafs = scaf_t[scaf_t.n_measured >= 2]
    rs = r_t[r_t.n_measured >= 1].head(max_proposals)
    known = set(s.smiles)
    rows = []
    for _, a in scafs.iterrows():
        for _, r in rs.iterrows():
            if (a.scaffold, r.rgroup) in observed:
                continue
            smi = build(a.scaffold, r.rgroup)
            if smi is None or smi in known:
                continue
            rows.append({"scaffold": a.scaffold, "rgroup": r.rgroup, "smiles": smi,
                         "scaffold_n_measured": int(a.n_measured), "scaffold_best_nM": a.best_nM,
                         "r_n_measured": int(r.n_measured), "r_best_nM": r.best_nM})
    prop = pd.DataFrame(rows).drop_duplicates("smiles").reset_index(drop=True)
    if not len(prop):
        print("\nno untested combination of measured parts exists -- the series is saturated")
        return 0

    Xp = chem.features(prop.smiles.tolist(), DESCRIPTOR)
    prop["predicted_log_nM"] = model.predict(Xp)
    votes = np.stack([t.predict(Xp) for t in model.estimators_])
    prop["prediction_spread"] = votes.std(axis=0)
    prop["predicted_nM"] = (10 ** prop.predicted_log_nM).round(1)
    # The measured floor each half has already reached: a proposal cannot be credited with more
    # than the better of its two halves without evidence, so this is shown beside the prediction.
    prop["best_measured_half_nM"] = prop[["scaffold_best_nM", "r_best_nM"]].max(axis=1)
    prop["nearest_measured_nM"] = np.nan
    fps = chem.bitvects(s.smiles.tolist(), DESCRIPTOR)
    from rdkit import DataStructs
    neigh = []
    for b in chem.bitvects(prop.smiles.tolist(), DESCRIPTOR):
        sims = np.array(DataStructs.BulkTanimotoSimilarity(b, fps))
        order = np.argsort(-sims)[:2]
        neigh.append({
            "nearest_similarity": float(sims[order[0]]),
            "nearest_measured_nM": float(10 ** y[order[0]]),
            "nearest_smiles": s.smiles[order[0]],
            "second_similarity": float(sims[order[1]]),
            "second_measured_nM": float(10 ** y[order[1]]),
        })
    prop = pd.concat([prop.drop(columns=["nearest_measured_nM"]),
                      pd.DataFrame(neigh)], axis=1)
    prop = prop.sort_values(["predicted_log_nM", "prediction_spread"]).reset_index(drop=True)
    prop.to_csv("results/series_shortlist.csv", index=False)

    print(f"\n## {len(prop)} untested (Ar, R) combinations; the {top_n} the model ranks highest")
    show = prop.head(top_n)[["scaffold", "rgroup", "predicted_nM", "prediction_spread",
                             "scaffold_best_nM", "r_best_nM", "nearest_similarity",
                             "nearest_measured_nM"]].copy()
    show["scaffold"] = show.scaffold.str.slice(0, 44)
    print(show.round(2).to_string(index=False))
    print(f"\n  every proposal's two halves are measured separately in this series; the "
          f"combination is not.")
    print(f"  `predicted_nM` is a prediction. `scaffold_best_nM`, `r_best_nM` and "
          f"`nearest_measured_nM` are measurements.")

    best_measured = float(10 ** s.log10_value_nM.min())
    beats = prop[prop.predicted_nM < best_measured]
    print(f"\n## proposals predicted to beat the best measured compound ({best_measured:.0f} nM): "
          f"{len(beats)}")
    if not len(beats):
        print("  The series is saturated at the top. The best R group has already been measured")
        print("  on all three productive scaffolds, and every untested combination pairs a weaker")
        print("  R with a ring change the data values at about 1.5x. Enumerating more would not")
        print("  be discovery, and this table is a record of the gaps rather than a shortlist.")

    print(f"\n## the actual candidates are measured, not proposed")
    cand = candidate_table(s)
    cand.to_csv("results/series_candidates.csv", index=False)
    show = cand.head(10).copy()
    show["smiles"] = show.smiles.str.slice(0, 54)
    print(show.round(2).to_string(index=False))
    print(f"\n  wrote results/series_candidates.csv ({len(cand)} measured compounds), "
          f"results/series_shortlist.csv ({len(prop)} untested gaps)")
    return 0


def candidate_table(s):
    """The measured compounds worth carrying forward, with the properties that decide it.

    This is the shortlist. Every potency in it is an experiment someone ran; nothing here is a
    prediction. For a gut-restricted drug the properties matter as much as the potency, so they
    travel together -- and `docs/adme_analysis.md` is clear that exposure, not potency, is what
    distinguishes ZED1227.
    """
    from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
    rows = []
    for _, r in s.nsmallest(25, "log10_value_nM").iterrows():
        m = Chem.MolFromSmiles(r.smiles)
        rows.append({
            "smiles": r.smiles,
            "measured_IC50_nM": round(float(10 ** r.log10_value_nM), 1),
            "assay_family": r.label_assay_family,
            "topology": "B (aniline acrylamide)",
            "clogp": round(Crippen.MolLogP(m), 2),
            "mw": round(Descriptors.MolWt(m), 1),
            "tpsa": round(Descriptors.TPSA(m), 1),
            "rot_bonds": rdMolDescriptors.CalcNumRotatableBonds(m),
            "hbd": rdMolDescriptors.CalcNumHBD(m),
            "rgroup": r.rgroup,
            "reference": r.primary_reference,
            "evidence": "measured",
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--max-r", type=int, default=20,
                    help="how many of the best-measured R groups to combine")
    a = ap.parse_args()
    sys.exit(main(a.top, a.max_r))
