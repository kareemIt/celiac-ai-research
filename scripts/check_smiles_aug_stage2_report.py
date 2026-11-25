"""Does every headline number in the stage-2 report still match the tables it came from?

Reuses the verification loop in scripts/check_smiles_aug_report.py rather than copying it, so all
three report guards apply one matching rule. Only the claim set differs.

Stage 2 reports a failure, which needs guarding at least as carefully as a success: the verdict
turns on counts of seeds, and a prose number drifting by a rounding step is how a reader comes to
believe a criterion was closer to passing than it was. Everything is recomputed from the per-seed
table, never from smiles_aug_stage2_summary.csv -- that file is written rounded, and re-rounding a
rounded number is the mistake being guarded against.

Usage: python scripts/check_smiles_aug_stage2_report.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd  # noqa: E402

from check_smiles_aug_report import main as run_check  # noqa: E402

REPORT = "docs/smiles_aug_stage2_2026-11-24.md"
ARM = "smilesaug_E2"
CONTROL = "tg2v2_det20"
SEEDS = (3, 4, 5, 6, 7)


def claims():
    """(label, computed value, decimals) for every number the report's argument rests on."""
    out = []
    ps = pd.read_csv("results/smiles_aug_stage2_per_seed.csv")
    arm = ps[ps.arm == ARM].set_index("seed")
    ctl = ps[ps.arm == CONTROL].set_index("seed")

    # --- section 3: the per-seed table, both arms -------------------------------------------------
    for seed in SEEDS:
        for tag, frame in (("E2", arm), ("control", ctl)):
            r = frame.loc[seed]
            out.append((f"seed {seed} {tag} canonical AUROC", r.auroc_canonical, 3))
            out.append((f"seed {seed} {tag} flip rate", r.flip_rate, 3))
            out.append((f"seed {seed} {tag} Spearman", r.spearman, 3))
            out.append((f"seed {seed} {tag} mean abs log-odds", r.mean_abs_logodds, 2))
        out.append((f"seed {seed} n molecules", arm.loc[seed].n_molecules, 0))

    # --- section 3: the mean row ------------------------------------------------------------------
    for tag, frame in (("E2", arm), ("control", ctl)):
        out.append((f"mean {tag} canonical AUROC", frame.auroc_canonical.mean(), 3))
        out.append((f"mean {tag} flip rate", frame.flip_rate.mean(), 3))
        out.append((f"mean {tag} Spearman", frame.spearman.mean(), 3))
        out.append((f"mean {tag} mean abs log-odds", frame.mean_abs_logodds.mean(), 2))

    # --- section 4: the paired deltas, at the 4 decimals the report quotes ------------------------
    # Paired per seed then averaged, which is what the analysis prints; averaging the two arm means
    # happens to agree here only because every seed is present in both arms.
    for col in ("auroc_rewritten", "auroc_drop", "flip_rate", "spearman", "mean_abs_logodds",
                "brier_canonical", "ece_canonical"):
        delta = (arm.loc[list(SEEDS), col] - ctl.loc[list(SEEDS), col]).mean()
        out.append((f"delta {col}", delta, 4))

    # --- sections 2 and 5: the two numbers the verdict and the mechanism rest on -------------------
    out.append(("mean canonical AUROC margin",
                (arm.loc[list(SEEDS), "auroc_canonical"]
                 - ctl.loc[list(SEEDS), "auroc_canonical"]).mean(), 3))
    out.append(("confidence ratio vs control",
                arm.mean_abs_logodds.mean() / ctl.mean_abs_logodds.mean(), 2))
    return out


if __name__ == "__main__":
    sys.exit(run_check(REPORT, claims))
