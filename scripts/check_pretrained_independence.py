"""Phase 4, step 1: which of our molecules are genuinely outside their pretrained model's training
set, before anything is evaluated against it.

The brief said to treat the 233 ChEMBL-only molecules as a candidate subset and not as proof of
independence until structures, identifiers and provenance had been checked. That caution was
warranted: half of them are stereochemical or protonation variants of molecules their model was
trained on, and in their feature space a stereoisomer is not merely similar, it is identical.

Exact SMILES matching is not enough for three reasons, each checked here:

  skeleton     the first block of an InChIKey ignores stereochemistry, isotopes and protonation,
               so it catches variants that differ only in those.
  fingerprint  Morgan at radius 2 and, more to the point, the RDKFingerprint their model uses are
               both stereo-blind. A candidate at Tanimoto 1.0 to a training molecule cannot be
               distinguished from it by their model at all.
  scaffold     a shared Bemis-Murcko scaffold is not leakage by itself, but it bounds how much
               novel chemistry the remainder actually represents, so it is reported alongside.

A molecule is called independent only if it fails every leakage test. Output:
results/pretrained_independence.csv (per molecule) and a printed summary. Nothing is loaded from
their repository here -- this step needs no pickle and so carries no execution risk.

Usage: python scripts/check_pretrained_independence.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from reproduce_wichka import RAW, their_labels  # noqa: E402
from src.data import tg2  # noqa: E402
from src.data.chem import canonical  # noqa: E402

NEAR_DUPLICATE = 0.99  # Tanimoto at or above this is a duplicate for a fingerprint model


def skeleton(smiles):
    """InChIKey first block: the constitution, ignoring stereochemistry and protonation."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol).split("-")[0]
    except Exception:
        return None       # InChI generation can fail on exotic valences; treated as unmatchable


def scaffold(smiles):
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(smiles)
    except Exception:
        return None


def main():
    RDLogger.DisableLog("rdApp.*")
    raw = pd.read_csv(RAW)
    raw["parent"] = raw.Smiles.map(canonical)
    trained, _ = their_labels(raw)
    trained["parent"] = trained.Smiles.map(canonical)

    train = sorted(set(trained.parent))          # what the shipped model was fitted on
    export = set(raw.parent)                     # everything in their export, trained on or not
    # Pinned to the superseded "drop" policy: these are the molecules the Phase 4 sandbox
    # evaluation actually scored. Re-running under tg2's corrected default would nominate a
    # different, larger candidate set and would require re-scoring their model to match.
    ours = tg2.combined("classification", blank_qualifier="drop")

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    def fp(s):
        return gen.GetFingerprint(Chem.MolFromSmiles(s))

    train_fps = [fp(s) for s in train]
    train_sk = {skeleton(s) for s in train} - {None}
    train_sc = {scaffold(s) for s in train} - {None}

    rows = []
    for s, y in zip(ours.smiles, ours.y):
        in_train = s in train
        in_export = s in export
        sim = max(DataStructs.BulkTanimotoSimilarity(fp(s), train_fps))
        sk, sc = skeleton(s), scaffold(s)
        rows.append({"smiles": s, "y": int(y), "in_their_training_set": in_train,
                     "in_their_export": in_export, "max_tanimoto_to_training": round(sim, 4),
                     "shares_skeleton": sk in train_sk, "shares_scaffold": sc in train_sc})
    d = pd.DataFrame(rows)
    # Independent means: not in the training set, not a constitutional variant of one, and not a
    # fingerprint duplicate of one. Scaffold overlap is reported but does not disqualify.
    d["independent"] = (~d.in_their_training_set & ~d.shares_skeleton
                        & (d.max_tanimoto_to_training < NEAR_DUPLICATE))
    d.to_csv(ROOT / "results" / "pretrained_independence.csv", index=False)

    cand = d[~d.in_their_export]
    ind = d[d.independent]
    print(f"our TG2 molecules                               {len(d)}")
    print(f"in their training set                           {int(d.in_their_training_set.sum())}")
    print(f"elsewhere in their export, not trained on       "
          f"{int((d.in_their_export & ~d.in_their_training_set).sum())}")
    print(f"candidate set, absent from their export         {len(cand)}")
    print("  of those, sharing an InChIKey skeleton with a training molecule "
          f"{int(cand.shares_skeleton.sum())}")
    print(f"  of those, Tanimoto >= {NEAR_DUPLICATE} to a training molecule        "
          f"{int((cand.max_tanimoto_to_training >= NEAR_DUPLICATE).sum())}")
    print(f"  median max-similarity to training             "
          f"{cand.max_tanimoto_to_training.median():.3f}")
    print(f"  sharing a Murcko scaffold with training       {int(cand.shares_scaffold.sum())}")
    print(f"\nINDEPENDENT after every check                   {len(ind)}"
          f"  ({int((ind.y == 1).sum())} active, {int((ind.y == 0).sum())} inactive)")
    print(f"  of those, still sharing a Murcko scaffold     {int(ind.shares_scaffold.sum())}")
    print(f"  median max-similarity to training             "
          f"{ind.max_tanimoto_to_training.median():.3f}")
    print("\nwrote results/pretrained_independence.csv")


if __name__ == "__main__":
    main()
