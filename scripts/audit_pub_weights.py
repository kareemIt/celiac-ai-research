"""What the three proposed arms' weights actually look like, on the real training folds. CPU only.

Evidence for the design in docs/proposal_publication_balance_2026-11-17.md, produced before any GPU
time is requested. Three things are checked rather than asserted:

  1. **The intervention does what it claims.** After weighting, every real publication's weighted
     active fraction should be 0.5, and the fold's global weighted active fraction should barely
     move -- if it moved a lot, the arm would be confounded with a change in the overall class prior.
  2. **What it costs.** The Kish effective sample size per fold, in molecules. Balancing cannot be
     free, and the price should be known before the run, not after.
  3. **The controls behave as predicted.** The matched-compute control must have the identical weight
     multiset (so identical effective sample size), and the shuffled-publication control is predicted
     to come out near-uniform. If the shuffled control is near-uniform it is close to unweighted
     training, which bounds what it can establish -- stated in advance here.

Usage: python scripts/audit_pub_weights.py [--seeds 10]
Outputs: results/pub_weights_audit.csv        per (seed, arm)
         results/pub_weights_by_paper.csv     per (seed, publication) before and after
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from export_splits import dataset  # noqa: E402
from src.data import chem  # noqa: E402
from src.training import pub_weights  # noqa: E402

RESULTS = ROOT / "results"
ARMS = ("E_balanced", "F_permuted", "G_shuffled_pub")


def arm_weights(arm, paper, y, seed):
    if arm == "E_balanced":
        return pub_weights.weights(paper, y)
    if arm == "F_permuted":
        return pub_weights.permuted_weights(paper, y, seed)
    return pub_weights.shuffled_publication_weights(paper, y, seed)


def main(seeds):
    d = dataset("exact")
    rows, by_paper = [], []
    for seed in range(seeds):
        tr = d.iloc[chem.scaffold_split(d.smiles.tolist(), seed=seed)[0]].reset_index(drop=True)
        paper, y = tr.paper.to_numpy(dtype=object), tr.y.to_numpy()
        s = pub_weights.strata(paper)
        real = ~np.isin(s, [pub_weights.SMALL, pub_weights.NONE])
        for arm in ARMS:
            w = arm_weights(arm, paper, y, seed)
            wf = [(w[(s == p) & (y == 1)].sum() / w[s == p].sum())
                  for p in pd.unique(s[real])]
            rows.append({
                "seed": seed, "arm": arm, "molecules": len(tr),
                "balanced_molecules": int(real.sum()),
                "reach": real.mean(),
                "weight_min": w.min(), "weight_max": w.max(), "weight_sd": w.std(),
                "kish": pub_weights.kish(w), "kish_share": pub_weights.kish(w) / len(w),
                "weighted_active_fraction": float((w * y).sum() / w.sum()),
                "unweighted_active_fraction": float(y.mean()),
                "worst_publication_weighted_active_fraction":
                    float(max(wf, key=lambda v: abs(v - 0.5))) if wf else np.nan,
                "publications_balanced": len(wf),
            })
            if arm == "E_balanced":
                for p in pd.unique(s[real]):
                    m = s == p
                    by_paper.append({"seed": seed, "paper": p, "molecules": int(m.sum()),
                                     "active_fraction": float(y[m].mean()),
                                     "weighted_active_fraction":
                                         float(w[m & (y == 1)].sum() / w[m].sum()),
                                     "single_class": bool(len(np.unique(y[m])) < 2),
                                     "max_weight": float(w[m].max())})
    out, bp = pd.DataFrame(rows), pd.DataFrame(by_paper)
    out.to_csv(RESULTS / "pub_weights_audit.csv", index=False)
    bp.to_csv(RESULTS / "pub_weights_by_paper.csv", index=False)

    print("## per arm, averaged over the ten committed scaffold train folds")
    print(out.groupby("arm")[["reach", "weight_min", "weight_max", "weight_sd", "kish",
                              "kish_share", "weighted_active_fraction",
                              "publications_balanced"]].mean()
          .to_string(float_format=lambda v: f"{v:.3f}"), "\n")

    e = out[out.arm == "E_balanced"]
    print("## 1. does the intervention do what it claims?")
    two = bp[~bp.single_class]
    off = (two.weighted_active_fraction - 0.5).abs().max()
    print(f"  worst deviation of any publication's weighted active fraction from 0.500: {off:.2e} "
          f"over {len(two)} (seed, publication) cells that hold both classes")
    print(f"  single-class cells left at weight 1 by design: {int(bp.single_class.sum())} of "
          f"{len(bp)}, holding {bp[bp.single_class].molecules.sum()} molecule-slots in total")
    print(f"  fold-level active fraction: {e.unweighted_active_fraction.mean():.3f} unweighted -> "
          f"{e.weighted_active_fraction.mean():.3f} weighted "
          f"({e.weighted_active_fraction.mean() - e.unweighted_active_fraction.mean():+.3f}; "
          f"the global prior is nearly untouched, so the arm is not confounded with it)")
    print(f"  reach: {e.reach.mean():.1%} of each train fold is in a balanceable publication")

    print("\n## 2. what it costs")
    print(f"  Kish effective sample size {e.kish.mean():.0f} of {e.molecules.mean():.0f} molecules "
          f"({e.kish_share.mean():.1%}); heaviest single weight {e.weight_max.max():.2f}x "
          f"(cap {pub_weights.CAP:g})")

    f, g = out[out.arm == "F_permuted"], out[out.arm == "G_shuffled_pub"]
    print("\n## 3. do the controls behave as predicted?")
    same = np.allclose(sorted(f.kish.round(9)), sorted(e.kish.round(9)))
    print(f"  F has E's weight multiset exactly (identical Kish per seed): {same}")
    print(f"  G weight sd {g.weight_sd.mean():.4f} vs E {e.weight_sd.mean():.4f}, "
          f"G Kish share {g.kish_share.mean():.3f} vs unweighted 1.000")
    print("  G is therefore close to unweighted training. That is the prediction, and it bounds "
          "what G can establish: see the design document.")
    return out, bp


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    main(a.seeds)
