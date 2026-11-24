"""Phase 4 evaluation of the SMILES-augmentation pilot.

Reads the per-arm rescores written by scripts/rescore_smiles_invariance.py (canonical scoring plus
evaluation re-spellings from the `random` family, which no arm was trained on) and reports every
metric the experiment prespecified.

**The grouping rule, which decides most of the numbers.** Several re-spellings of one molecule are
not several observations: they share a molecule, a fold and a model. So every statistic aggregates
to the molecule first, then to the seed, and arms are compared paired by seed. Nothing here treats
a re-spelling as an independent sample, and with three seeds nothing here is a significance claim.

Usage: python scripts/analyse_smiles_aug.py [--arms smilesaug_A,smilesaug_B,smilesaug_C]
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

OUT_SEED = "results/smiles_aug_per_seed.csv"
OUT_SUMMARY = "results/smiles_aug_summary.csv"
OUT_MOL = "results/smiles_aug_per_molecule.csv"
LABEL = {"smilesaug_A": "A canonical", "smilesaug_B": "B repeat (matched compute)",
         "smilesaug_C": "C variant (augmented)"}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def load(arms):
    frames = []
    for t in arms:
        p = f"results/qwen_smiles_invariance_{t}.csv"
        if not os.path.exists(p):
            print(f"  (missing {p}; arm skipped)")
            continue
        d = pd.read_csv(p)
        d["arm"] = t
        frames.append(d)
    if not frames:
        raise SystemExit("no arm rescores found; run rescore_smiles_invariance.py per arm first")
    return pd.concat(frames, ignore_index=True)


def per_seed_metrics(d):
    """One row per (arm, seed). Canonical metrics, then rewriting metrics aggregated correctly."""
    rows = []
    for (arm, seed), g in d.groupby(["arm", "seed"]):
        can = g[g.variant == 0]
        var = g[g.variant > 0]
        if can.y.nunique() < 2:
            continue
        p_can = sigmoid(can.logodds)
        r = {"arm": arm, "seed": seed, "n_molecules": len(can),
             "auroc_canonical": roc_auc_score(can.y, can.logodds),
             "auprc_canonical": average_precision_score(can.y, can.logodds),
             "brier_canonical": float(np.mean((can.y - p_can) ** 2)),
             "logloss_canonical": log_loss(can.y, np.clip(p_can, 1e-6, 1 - 1e-6), labels=[0, 1])}

        # Rewritten AUROC/AUPRC: scored once per re-spelling INDEX (each index is a complete
        # alternative test set), then averaged. Pooling every re-spelling into one scoring would
        # silently multiply the sample size by four.
        aurocs, auprcs, rhos = [], [], []
        for _, gv in var.groupby("variant"):
            if gv.y.nunique() < 2 or len(gv) < 8:
                continue
            aurocs.append(roc_auc_score(gv.y, gv.logodds))
            auprcs.append(average_precision_score(gv.y, gv.logodds))
            ref = can.set_index("smiles").logodds.reindex(gv.smiles).to_numpy()
            rhos.append(stats.spearmanr(ref, gv.logodds).statistic)
        r["auroc_rewritten"] = float(np.mean(aurocs)) if aurocs else np.nan
        r["auprc_rewritten"] = float(np.mean(auprcs)) if auprcs else np.nan
        r["auroc_drop"] = r["auroc_canonical"] - r["auroc_rewritten"]
        r["spearman"] = float(np.mean(rhos)) if rhos else np.nan

        # How decisive the arm is at all. A model whose log-odds shrink toward zero looks more
        # "consistent" on some measures and less on others, so the scale is reported beside every
        # stability number rather than left for the reader to assume.
        r["mean_abs_logodds"] = float(np.mean(np.abs(can.logodds)))
        r["sd_logodds"] = float(np.std(can.logodds, ddof=1))

        # Flip rate and log-odds shift: per molecule first, then averaged over molecules.
        ref = can.set_index("smiles")
        per_mol = []
        for smi, gm in var.groupby("smiles"):
            if smi not in ref.index:
                continue
            c = float(ref.loc[smi].logodds)
            per_mol.append({"smiles": smi, "arm": arm, "seed": seed,
                            "named": bool(ref.loc[smi].named),
                            "canon_abs": abs(c),
                            "flip": float(np.mean((gm.logodds > 0) != (c > 0))),
                            "abs_shift": float(np.mean(np.abs(gm.logodds - c)))})
        pm = pd.DataFrame(per_mol)
        r["flip_rate"] = float(pm.flip.mean()) if len(pm) else np.nan
        r["abs_logodds_shift"] = float(pm.abs_shift.mean()) if len(pm) else np.nan
        # Scale-free: a shift of 0.5 means something different to a model whose log-odds span 1
        # than to one whose log-odds span 5. This is the number to read if the arms differ in
        # confidence, and it is why `mean_abs_logodds` sits next to it.
        r["shift_over_sd"] = (r["abs_logodds_shift"] / r["sd_logodds"]
                              if r["sd_logodds"] > 0 else np.nan)
        # Flips among molecules the arm was *not* already undecided about. A prediction sitting on
        # the boundary flips for free, so a drop in overall flip rate that disappears here is a
        # drop in decisiveness rather than a gain in consistency.
        if len(pm):
            conf = pm[pm.canon_abs >= pm.canon_abs.median()]
            r["flip_rate_confident_half"] = float(conf.flip.mean()) if len(conf) else np.nan
        else:
            r["flip_rate_confident_half"] = np.nan
        for lab, sub in [("named", pm[pm.named] if len(pm) else pm),
                         ("unnamed", pm[~pm.named] if len(pm) else pm)]:
            r[f"flip_rate_{lab}"] = float(sub.flip.mean()) if len(sub) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def per_molecule(d):
    """Per (arm, seed, molecule) flip and shift, for the consistency question."""
    out = []
    for (arm, seed), g in d.groupby(["arm", "seed"]):
        ref = g[g.variant == 0].set_index("smiles")
        for smi, gm in g[g.variant > 0].groupby("smiles"):
            if smi not in ref.index:
                continue
            c = float(ref.loc[smi].logodds)
            out.append({"arm": arm, "seed": seed, "smiles": smi,
                        "y": int(ref.loc[smi].y), "named": bool(ref.loc[smi].named),
                        "canonical_logodds": c, "n_variants": len(gm),
                        "flip": float(np.mean((gm.logodds > 0) != (c > 0))),
                        "abs_shift": float(np.mean(np.abs(gm.logodds - c)))})
    return pd.DataFrame(out)


def main(arms):
    d = load(arms)
    ps = per_seed_metrics(d)
    ps.to_csv(OUT_SEED, index=False)
    pm = per_molecule(d)
    pm.to_csv(OUT_MOL, index=False)

    cols = ["auroc_canonical", "auprc_canonical", "brier_canonical", "logloss_canonical",
            "auroc_rewritten", "auprc_rewritten", "auroc_drop", "spearman", "flip_rate",
            "flip_rate_confident_half", "abs_logodds_shift", "shift_over_sd",
            "mean_abs_logodds", "sd_logodds", "flip_rate_named", "flip_rate_unnamed"]
    summary = ps.groupby("arm")[cols].mean().round(4)
    summary.insert(0, "seeds", ps.groupby("arm").seed.nunique())
    summary.to_csv(OUT_SUMMARY)

    print("\n## Per-arm means over seeds (3 seeds: descriptive, not significance)\n")
    print(summary.rename(index=LABEL).to_string())

    print("\n## Prespecified pilot targets\n")
    for arm, r in summary.iterrows():
        checks = [("flip rate < 10%", r.flip_rate < 0.10, f"{r.flip_rate:.1%}"),
                  ("Spearman > 0.90", r.spearman > 0.90, f"{r.spearman:.3f}")]
        print(f"{LABEL.get(arm, arm)}: " +
              "  ".join(f"{n} {'MET' if ok else 'not met'} ({v})" for n, ok, v in checks))

    if len(summary) > 1 and "smilesaug_A" in summary.index:
        print("\n## Against arm A, paired by seed\n")
        base = ps[ps.arm == "smilesaug_A"].set_index("seed")
        for arm in [a for a in arms if a != "smilesaug_A" and a in set(ps.arm)]:
            other = ps[ps.arm == arm].set_index("seed")
            shared = sorted(set(base.index) & set(other.index))
            if not shared:
                continue
            print(f"{LABEL.get(arm, arm)} (n={len(shared)} seeds)")
            for c in ["flip_rate", "flip_rate_confident_half", "spearman", "shift_over_sd",
                      "mean_abs_logodds", "auroc_canonical", "auroc_rewritten", "auroc_drop",
                      "brier_canonical"]:
                dlt = other.loc[shared, c] - base.loc[shared, c]
                sign = f"{int((dlt > 0).sum())}/{len(shared)} seeds up"
                print(f"  {c:20s} {dlt.mean():+.4f}   ({sign})")

    print(f"\n-> {OUT_SEED}, {OUT_SUMMARY}, {OUT_MOL}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="smilesaug_A,smilesaug_B,smilesaug_C")
    a = ap.parse_args()
    main(a.arms.split(","))
