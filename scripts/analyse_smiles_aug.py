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

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from src.evaluation.metrics import ece

KINDS = ("per_seed", "summary", "per_molecule", "slices")
# --prefix keeps a later experiment from overwriting an earlier one's tables. The k=4 pilot's four
# files are committed evidence for docs/smiles_aug_pilot_2026-11-24.md; the budget-neutral arms
# write results/smiles_aug_stage1_*.csv instead.
DEFAULT_PREFIX = "smiles_aug"
LABEL = {"smilesaug_A": "A canonical (share 100%)", "smilesaug_B": "B repeat (matched compute)",
         "smilesaug_C": "C variant (augmented, 4.9x exposure)",
         "smilesaug_D": "D substitute uniform (share ~20%)",
         "smilesaug_E": "E substitute mixture (share 50%)",
         "smilesaug_G": "G substitute variant-only (share 0%)",
         "smilesaug_E2": "E substitute mixture (share 50%), confirmation seeds",
         "tg2v2_det20": "A canonical (share 100%), from the committed det20 adapters"}
# Fixed in docs/smiles_aug_followup_design_2026-11-24.md section 4 before any arm was trained.
STAGE1 = {"flip_rate_max": 0.12, "spearman_min": 0.85,
          "auroc_margin_mean": -0.03, "auroc_margin_seed": -0.05, "confidence_floor": 0.75}
# Stage 2, same section: sign reproduction on >= 4/5 seeds, and the canonical margin kept with
# >= 3/5 seeds inside -0.05. Deliberately NOT the stage-1 set: stage 2 has no absolute flip-rate or
# Spearman threshold and no timidity test, because confirmation asks whether the development result
# reproduces, not whether it would have qualified again.
STAGE2 = {"sign_seeds_min": 4, "auroc_margin_mean": -0.03,
          "auroc_margin_seed": -0.05, "seeds_within_margin_min": 3, "seeds_expected": 5}
EXEMPT_FROM_CANONICAL = {"smilesaug_G"}   # the mechanism probe; it cannot be promoted


def outputs(prefix):
    return {k: f"results/{prefix}_{k}.csv" for k in KINDS}


def stage1_verdicts(base, other, shared, arm):
    """The four prespecified promotion criteria, evaluated paired by seed against arm A."""
    n = len(shared)
    fr, sp = other.loc[shared, "flip_rate"], other.loc[shared, "spearman"]
    dauroc = other.loc[shared, "auroc_canonical"] - base.loc[shared, "auroc_canonical"]
    conf = other.loc[shared, "mean_abs_logodds"].mean() / base.loc[shared, "mean_abs_logodds"].mean()
    half = other.loc[shared, "flip_rate_confident_half"] - base.loc[shared, "flip_rate_confident_half"]
    out = [
        ("1 flip rate", fr.mean() < STAGE1["flip_rate_max"]
         and int((fr.to_numpy() < base.loc[shared, "flip_rate"].to_numpy()).sum()) == n,
         f"{fr.mean():.1%} mean, below arm A on "
         f"{int((fr.to_numpy() < base.loc[shared, 'flip_rate'].to_numpy()).sum())}/{n}"),
        ("2 Spearman", sp.mean() > STAGE1["spearman_min"]
         and int((sp.to_numpy() > base.loc[shared, "spearman"].to_numpy()).sum()) == n,
         f"{sp.mean():.3f} mean, above arm A on "
         f"{int((sp.to_numpy() > base.loc[shared, 'spearman'].to_numpy()).sum())}/{n}"),
        ("3 canonical AUROC", dauroc.mean() >= STAGE1["auroc_margin_mean"]
         and bool(dauroc.min() >= STAGE1["auroc_margin_seed"]),
         f"{dauroc.mean():+.3f} mean, worst seed {dauroc.min():+.3f}"),
        ("4 not timidity", conf >= STAGE1["confidence_floor"] and int((half < 0).sum()) == n,
         f"confidence {conf:.2f}x arm A, confident-half flips lower on {int((half < 0).sum())}/{n}"),
    ]
    if arm in EXEMPT_FROM_CANONICAL:
        out[2] = (out[2][0] + " (exempt)", None, out[2][2] + " -- mechanism probe, not promoted")
    return out


def stage2_verdicts(base, other, shared):
    """The two prespecified confirmation criteria (design section 4, "Stage 2").

    The thresholds are counts of seeds, fixed as 4/5 and 3/5, so they are only meaningful on the
    five prespecified folds. A different seed count is reported as such rather than rescaled into a
    proportion -- rescaling a prespecified count is how a criterion quietly becomes a choice.
    """
    n = len(shared)
    fr_down = int((other.loc[shared, "flip_rate"].to_numpy()
                   < base.loc[shared, "flip_rate"].to_numpy()).sum())
    sp_up = int((other.loc[shared, "spearman"].to_numpy()
                 > base.loc[shared, "spearman"].to_numpy()).sum())
    dauroc = other.loc[shared, "auroc_canonical"] - base.loc[shared, "auroc_canonical"]
    within = int((dauroc >= STAGE2["auroc_margin_seed"]).sum())
    if n != STAGE2["seeds_expected"]:
        return [("seed count", False,
                 f"{n} seeds scored, but the criteria are fixed at 4/5 and 3/5 -- not evaluable")]
    return [
        ("1 flip rate sign reproduces", fr_down >= STAGE2["sign_seeds_min"],
         f"lower than the control on {fr_down}/{n} seeds (need "
         f"{STAGE2['sign_seeds_min']}/{n})"),
        ("2 Spearman sign reproduces", sp_up >= STAGE2["sign_seeds_min"],
         f"higher than the control on {sp_up}/{n} seeds (need "
         f"{STAGE2['sign_seeds_min']}/{n})"),
        ("3 canonical AUROC margin",
         bool(dauroc.mean() >= STAGE2["auroc_margin_mean"]
              and within >= STAGE2["seeds_within_margin_min"]),
         f"{dauroc.mean():+.3f} mean (need >= {STAGE2['auroc_margin_mean']:+.2f}), "
         f"{within}/{n} seeds >= {STAGE2['auroc_margin_seed']:+.2f} (need "
         f"{STAGE2['seeds_within_margin_min']}/{n})"),
    ]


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
             "ece_canonical": float(ece(can.y.to_numpy(), p_can)),
             "logloss_canonical": log_loss(can.y, np.clip(p_can, 1e-6, 1 - 1e-6), labels=[0, 1])}

        # Rewritten AUROC/AUPRC: scored once per re-spelling INDEX (each index is a complete
        # alternative test set), then averaged. Pooling every re-spelling into one scoring would
        # silently multiply the sample size by four.
        aurocs, auprcs, rhos, briers, eces, lls = [], [], [], [], [], []
        for _, gv in var.groupby("variant"):
            if gv.y.nunique() < 2 or len(gv) < 8:
                continue
            aurocs.append(roc_auc_score(gv.y, gv.logodds))
            auprcs.append(average_precision_score(gv.y, gv.logodds))
            p_v = sigmoid(gv.logodds)
            briers.append(float(np.mean((gv.y - p_v) ** 2)))
            eces.append(float(ece(gv.y.to_numpy(), p_v)))
            lls.append(log_loss(gv.y, np.clip(p_v, 1e-6, 1 - 1e-6), labels=[0, 1]))
            ref = can.set_index("smiles").logodds.reindex(gv.smiles).to_numpy()
            rhos.append(stats.spearmanr(ref, gv.logodds).statistic)
        r["auroc_rewritten"] = float(np.mean(aurocs)) if aurocs else np.nan
        r["auprc_rewritten"] = float(np.mean(auprcs)) if auprcs else np.nan
        r["brier_rewritten"] = float(np.mean(briers)) if briers else np.nan
        r["ece_rewritten"] = float(np.mean(eces)) if eces else np.nan
        r["logloss_rewritten"] = float(np.mean(lls)) if lls else np.nan
        r["auroc_drop"] = r["auroc_canonical"] - r["auroc_rewritten"]
        r["auprc_drop"] = r["auprc_canonical"] - r["auprc_rewritten"]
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
        # Canonical discrimination split the same way. A named molecule can be recognised from the
        # name alone, so the unnamed subset is the one that actually tests reading the string.
        for lab, sub in [("named", can[can.named]), ("unnamed", can[~can.named])]:
            r[f"auroc_canonical_{lab}"] = (roc_auc_score(sub.y, sub.logodds)
                                           if sub.y.nunique() == 2 else np.nan)
            r[f"n_{lab}"] = len(sub)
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


def slices(d):
    """Canonical performance by nearest-train similarity, and on MoleculeACE cliff pairs.

    Both reuse scripts/analyse_qwen_errors.py rather than reimplementing them, so the pilot's
    "unfamiliar scaffold" bands and cliff scoring are the same ones the manuscript already uses.
    Sample sizes here are tiny -- three seeds of a ~69-molecule test fold -- so these are reported
    with their counts and read as descriptive only.
    """
    from analyse_qwen_errors import cliff_accuracy, nearest_train_similarity, similarity_bins

    can = d[d.variant == 0].copy()
    preds = pd.DataFrame({"model": can.arm, "seed": can.seed, "smiles": can.smiles,
                          "y": can.y, "p": sigmoid(can.logodds)})
    sim = nearest_train_similarity()
    sim = sim[sim.seed.isin(preds.seed.unique())]
    bands = similarity_bins(preds, sim)
    bands["slice"] = "similarity_band:" + bands.band
    cliffs = cliff_accuracy(preds)
    agg = (cliffs.groupby(["model", "pair_kind"])
           .agg(value=("value", "mean"), pairs=("pairs", "sum"), seeds_scored=("seed", "nunique"))
           .reset_index())
    agg["slice"] = "pairwise_accuracy:" + agg.pair_kind
    out = pd.concat([
        bands.rename(columns={"auroc_mean": "value"})[
            ["model", "slice", "value", "molecules", "seeds_scored"]],
        agg.rename(columns={"pairs": "molecules"})[
            ["model", "slice", "value", "molecules", "seeds_scored"]],
    ], ignore_index=True)
    return out


def main(arms, prefix=DEFAULT_PREFIX, criteria="pilot", control="smilesaug_A"):
    o = outputs(prefix)
    d = load(arms)
    ps = per_seed_metrics(d)
    ps.to_csv(o["per_seed"], index=False)
    pm = per_molecule(d)
    pm.to_csv(o["per_molecule"], index=False)

    cols = ["auroc_canonical", "auprc_canonical", "brier_canonical", "ece_canonical",
            "logloss_canonical", "auroc_rewritten", "auprc_rewritten", "brier_rewritten",
            "ece_rewritten", "logloss_rewritten", "auroc_drop", "auprc_drop", "spearman",
            "flip_rate", "flip_rate_confident_half", "abs_logodds_shift", "shift_over_sd",
            "mean_abs_logodds", "sd_logodds", "flip_rate_named", "flip_rate_unnamed",
            "auroc_canonical_named", "auroc_canonical_unnamed", "n_named", "n_unnamed"]
    summary = ps.groupby("arm")[cols].mean().round(4)
    summary.insert(0, "seeds", ps.groupby("arm").seed.nunique())
    summary.to_csv(o["summary"])

    print(f"\n## Per-arm means over seeds ({ps.seed.nunique()} seeds: descriptive, "
          "not significance)\n")
    print(summary.rename(index=LABEL).to_string())

    if criteria == "pilot":
        print("\n## Prespecified pilot targets\n")
        for arm, r in summary.iterrows():
            checks = [("flip rate < 10%", r.flip_rate < 0.10, f"{r.flip_rate:.1%}"),
                      ("Spearman > 0.90", r.spearman > 0.90, f"{r.spearman:.3f}")]
            print(f"{LABEL.get(arm, arm)}: " +
                  "  ".join(f"{n} {'MET' if ok else 'not met'} ({v})" for n, ok, v in checks))

    # Keyed on `control`, not on a literal arm name. When this gate read "smilesaug_A" it silently
    # skipped the whole block -- paired deltas AND the prespecified verdicts -- for every control
    # but stage 1's, so stage 2's confirmation criteria went unevaluated and unmentioned.
    if len(summary) > 1 and control in summary.index:
        print(f"\n## Against {LABEL.get(control, control)}, paired by seed\n")
        base = ps[ps.arm == control].set_index("seed")
        for arm in [a for a in arms if a != control and a in set(ps.arm)]:
            other = ps[ps.arm == arm].set_index("seed")
            shared = sorted(set(base.index) & set(other.index))
            if not shared:
                continue
            print(f"{LABEL.get(arm, arm)} (n={len(shared)} seeds)")
            for c in ["flip_rate", "flip_rate_confident_half", "spearman", "shift_over_sd",
                      "mean_abs_logodds", "auroc_canonical", "auroc_rewritten", "auroc_drop",
                      "brier_canonical", "ece_canonical"]:
                dlt = other.loc[shared, c] - base.loc[shared, c]
                sign = f"{int((dlt > 0).sum())}/{len(shared)} seeds up"
                print(f"  {c:22s} {dlt.mean():+.4f}   ({sign})")
            verdicts = (stage1_verdicts(base, other, shared, arm) if criteria == "stage1"
                        else stage2_verdicts(base, other, shared) if criteria == "stage2"
                        else [])
            for name, ok, detail in verdicts:
                verdict = "n/a" if ok is None else ("MET" if ok else "FAILED")
                print(f"  criterion {name:28s} {verdict:7s} {detail}")

    print("\n## Per-seed results (every seed, not just the mean)\n")
    print(ps[["arm", "seed", "n_molecules", "auroc_canonical", "auroc_rewritten", "spearman",
              "flip_rate", "flip_rate_confident_half", "mean_abs_logodds",
              "brier_canonical", "ece_canonical"]].round(4).to_string(index=False))

    try:
        sl = slices(d)
        sl.to_csv(o["slices"], index=False)
        print("\n## Unfamiliar scaffolds and activity cliffs (descriptive; note the counts)\n")
        print(sl.round(3).to_string(index=False))
    except Exception as exc:          # a missing cliff/split input must not lose the main analysis
        print(f"\n(slice analysis unavailable: {type(exc).__name__}: {exc})")

    print("\n-> " + ", ".join(o[k] for k in KINDS))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="smilesaug_A,smilesaug_B,smilesaug_C")
    ap.add_argument("--prefix", default=DEFAULT_PREFIX,
                    help="output file prefix; the default writes the k=4 pilot's committed tables")
    # "none" exists for the stage-3 epoch curve: printing the pilot's absolute targets, or stage 2's
    # confirmation criteria, against intermediate checkpoints would attach a prespecified verdict to
    # a comparison it was never written for.
    ap.add_argument("--criteria", default="pilot", choices=["pilot", "stage1", "stage2", "none"],
                    help="which prespecified criteria to print; 'stage1' is the budget-neutral "
                         "design's four promotion criteria and 'stage2' its two confirmation "
                         "criteria, both paired against the control arm")
    ap.add_argument("--control", default="smilesaug_A",
                    help="the arm everything is paired against; stage 2's control is the committed "
                         "det20 run, scored by inference rather than retrained")
    a = ap.parse_args()
    main(a.arms.split(","), a.prefix, a.criteria, a.control)
