"""Does every headline number in the stage-3 step-A report still match the tables it came from?

Reuses the verification loop in scripts/check_smiles_aug_report.py, like the pilot, stage-1 and
stage-2 guards, so all four apply one matching rule.

This report's argument is a monotone trend across three epochs, so it is the one most easily
damaged by a single drifted digit: a mis-transcribed middle epoch turns a clean trade-off into
noise. Everything is recomputed from the per-seed table.

Usage: python scripts/check_smiles_aug_stage3a_report.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd  # noqa: E402

from check_smiles_aug_report import main as run_check  # noqa: E402

REPORT = "docs/smiles_aug_stage3a_2026-11-24.md"
CONTROL = "tg2v2_det20"
EPOCHS = (1, 2, 3)
# The control's own selected epoch per seed, from results/jev_qlora_tg2_tg2v2_det20.csv.
CONTROL_EPOCH = {3: 1, 4: 2, 5: 2, 6: 2, 7: 1}


def claims():
    """(label, computed value, decimals) for every number the report's argument rests on."""
    out = []
    ps = pd.read_csv("results/smiles_aug_stage3a_per_seed.csv")
    a = ps.set_index(["arm", "seed"])

    # --- section 1: the epoch curve, at the 4 decimals the table quotes ---------------------------
    for ep in EPOCHS:
        g = ps[ps.arm == f"smilesaug_E2_ep{ep}"]
        for col in ("auroc_canonical", "auroc_rewritten", "spearman", "flip_rate",
                    "flip_rate_confident_half", "mean_abs_logodds"):
            out.append((f"epoch {ep} {col}", g[col].mean(), 4))
    ctl = ps[ps.arm == CONTROL]
    for col in ("auroc_canonical", "auroc_rewritten", "spearman", "flip_rate",
                "flip_rate_confident_half", "mean_abs_logodds"):
        out.append((f"control {col}", ctl[col].mean(), 4))

    # --- section 1 prose: the monotone trends and the epoch-1 gap, at 3 decimals -------------------
    for ep in EPOCHS:
        g = ps[ps.arm == f"smilesaug_E2_ep{ep}"]
        out.append((f"epoch {ep} canonical AUROC (3dp)", g.auroc_canonical.mean(), 3))
        out.append((f"epoch {ep} Spearman (3dp)", g.spearman.mean(), 3))
    out.append(("epoch 1 canonical AUROC cost vs control",
                ctl.auroc_canonical.mean() - ps[ps.arm == "smilesaug_E2_ep1"].auroc_canonical.mean(),
                3))

    # --- section 4: the matched-epoch read-off ----------------------------------------------------
    for seed, ep in CONTROL_EPOCH.items():
        x = a.loc[(f"smilesaug_E2_ep{ep}", seed)]
        c = a.loc[(CONTROL, seed)]
        out.append((f"matched seed {seed} E2 flip", x.flip_rate, 3))
        out.append((f"matched seed {seed} control flip", c.flip_rate, 3))
        out.append((f"matched seed {seed} E2 Spearman", x.spearman, 3))
        out.append((f"matched seed {seed} control Spearman", c.spearman, 3))

    # --- section 7: the one per-seed swing the limitations quote ----------------------------------
    for ep in EPOCHS:
        out.append((f"seed 6 epoch {ep} flip", a.loc[(f"smilesaug_E2_ep{ep}", 6)].flip_rate, 3))
    return out


if __name__ == "__main__":
    sys.exit(run_check(REPORT, claims))
