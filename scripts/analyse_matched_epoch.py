"""Stage 3 step B: the mixture against the canonical control at matched checkpoint epochs.

Step A found arm E2 trading invariance for canonical accuracy across its epochs. The open question
is whether the canonical arm does the same: if early checkpoints are simply more invariant whatever
they were trained on, the augmentation buys nothing and the effect is checkpoint age, not
representation diversity. This compares the two arms cell by cell, 5 seeds x 3 epochs.

Prespecified in docs/smiles_aug_stage3_design_2026-11-24.md section "Step B", before the control
existed: supported if E2's flip rate is lower on >= 10 of 15 (seed, epoch) cells AND its Spearman
higher on >= 10 of 15. A split verdict is reported as split. Nothing here promotes an arm.

The counts are fixed at 10/15, so a different cell total is reported as not evaluable rather than
rescaled -- rescaling a prespecified count is how a criterion quietly becomes a choice.

Usage: python scripts/analyse_matched_epoch.py [--arm smilesaug_E2] [--control smilesaug_A2]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd  # noqa: E402

from analyse_smiles_aug import load, per_seed_metrics  # noqa: E402

EPOCHS = (1, 2, 3)
SEEDS = (3, 4, 5, 6, 7)
CELLS_EXPECTED = len(EPOCHS) * len(SEEDS)
SUPPORT_MIN = 10


def cells(arm="smilesaug_E2", control="smilesaug_A2", epochs=EPOCHS, seeds=SEEDS):
    """One row per (seed, epoch) with both arms' invariance, from the per-epoch rescores."""
    tags = [f"{t}_ep{e}" for t in (arm, control) for e in epochs]
    ps = per_seed_metrics(load(tags)).set_index(["arm", "seed"])
    rows = []
    for e in epochs:
        for s in seeds:
            ka, kc = (f"{arm}_ep{e}", s), (f"{control}_ep{e}", s)
            if ka not in ps.index or kc not in ps.index:
                continue
            x, c = ps.loc[ka], ps.loc[kc]
            rows.append({"seed": s, "epoch": e,
                         "arm_flip": x.flip_rate, "ctl_flip": c.flip_rate,
                         "arm_spearman": x.spearman, "ctl_spearman": c.spearman,
                         "arm_auroc": x.auroc_canonical, "ctl_auroc": c.auroc_canonical,
                         "arm_conf": x.mean_abs_logodds, "ctl_conf": c.mean_abs_logodds})
    return pd.DataFrame(rows)


def verdicts(table, support_min=SUPPORT_MIN, cells_expected=CELLS_EXPECTED):
    """The two prespecified step-B criteria, counted over (seed, epoch) cells."""
    n = len(table)
    if n != cells_expected:
        return [("cell count", False,
                 f"{n} cells scored, but the criteria are fixed at {support_min}/{cells_expected}"
                 f" -- not evaluable")]
    fr = int((table.arm_flip < table.ctl_flip).sum())
    sp = int((table.arm_spearman > table.ctl_spearman).sum())
    return [
        ("1 flip rate lower at matched epochs", fr >= support_min,
         f"lower on {fr}/{n} cells (need {support_min}/{cells_expected})"),
        ("2 Spearman higher at matched epochs", sp >= support_min,
         f"higher on {sp}/{n} cells (need {support_min}/{cells_expected})"),
    ]


def main(arm="smilesaug_E2", control="smilesaug_A2"):
    t = cells(arm, control)
    print(f"\n## {arm} vs {control}, matched (seed, epoch) cells\n")
    print(t.round(4).to_string(index=False))

    print("\n## Per-epoch means, both arms\n")
    g = t.groupby("epoch")
    print(pd.DataFrame({
        "arm_flip": g.arm_flip.mean(), "ctl_flip": g.ctl_flip.mean(),
        "arm_spearman": g.arm_spearman.mean(), "ctl_spearman": g.ctl_spearman.mean(),
        "arm_auroc": g.arm_auroc.mean(), "ctl_auroc": g.ctl_auroc.mean(),
        "arm_conf": g.arm_conf.mean(), "ctl_conf": g.ctl_conf.mean()}).round(4).to_string())

    print("\n## Prespecified step-B verdicts\n")
    for name, ok, detail in verdicts(t):
        print(f"  criterion {name:38s} {'MET' if ok else 'FAILED':7s} {detail}")

    # The control's own curve is the question step A could not answer: does canonical training also
    # trade invariance for accuracy, or is the trade specific to the mixture?
    print("\n## Does the CONTROL trade invariance for accuracy across its own epochs?\n")
    c = pd.DataFrame({"flip": g.ctl_flip.mean(), "spearman": g.ctl_spearman.mean(),
                      "canonical_auroc": g.ctl_auroc.mean()}).round(4)
    print(c.to_string())
    print(f"\n  control canonical AUROC monotone rising: "
          f"{bool(c.canonical_auroc.is_monotonic_increasing)}")
    print(f"  control Spearman monotone falling:        "
          f"{bool(c.spearman.is_monotonic_decreasing)}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="smilesaug_E2")
    ap.add_argument("--control", default="smilesaug_A2")
    a = ap.parse_args()
    sys.exit(main(a.arm, a.control))
