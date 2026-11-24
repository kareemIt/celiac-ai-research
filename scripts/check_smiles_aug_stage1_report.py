"""Does every headline number in the stage-1 report still match the tables it came from?

Same contract as scripts/check_smiles_aug_report.py, and it reuses that script's verification loop
rather than copying it, so both guards apply one matching rule. Only the claim set differs.

Stage 1's argument turns on small differences -- arm E's canonical AUROC cost is -0.001 and the
promotion criterion is -0.03 -- so a prose number that drifted by a rounding step could flip a
verdict in the reader's mind while every table stayed correct. That is the failure this catches.

Everything is recomputed from results/ and from the per-seed table, never from
smiles_aug_stage1_summary.csv: that file is written rounded, and re-rounding a rounded number is
the exact mistake being guarded against.

Usage: python scripts/check_smiles_aug_stage1_report.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from check_smiles_aug_report import main as run_check  # noqa: E402

REPORT = "docs/smiles_aug_stage1_2026-11-24.md"
ARMS = {"smilesaug_A": "A", "smilesaug_D": "D", "smilesaug_E": "E", "smilesaug_G": "G"}
SEEDS = (0, 1, 2)


def matched_epoch_valid_auroc(tag):
    """Mean-over-seeds validation AUROC per epoch, recomputed from the per-epoch log-odds.

    The validation fold on purpose: section 5 of the report compares arms at matched epochs, and
    using the selection metric keeps the test fold out of a comparison made after the fact.
    """
    d = pd.read_csv(f"results/jev_qlora_epochs_{tag}.csv")
    d = d[d.fold == "valid"]
    per = {(s, e): (roc_auc_score(g.y, g.logodds) if g.y.nunique() > 1 else np.nan)
           for (s, e), g in d.groupby(["seed", "epoch"])}
    return pd.Series(per).unstack(0).mean(axis=1)


def claims():
    """(label, computed value, decimals) for every number the report's argument rests on."""
    out = []
    ps = pd.read_csv("results/smiles_aug_stage1_per_seed.csv").set_index(["arm", "seed"])
    s = ps.groupby(level="arm").mean(numeric_only=True)

    # --- arm means: the four-point share curve ---------------------------------------------------
    for tag, name in ARMS.items():
        r = s.loc[tag]
        out.append((f"{name} canonical AUROC", r.auroc_canonical, 3))
        out.append((f"{name} rewritten AUROC", r.auroc_rewritten, 3))
        out.append((f"{name} Spearman", r.spearman, 3))
        out.append((f"{name} flip rate", r.flip_rate, 3))
        # Only arms A and E have their flip rate quoted as a percentage in the prose; checking a
        # percentage the report never writes would fail on a claim nobody made.
        if name in ("A", "E"):
            out.append((f"{name} flip rate %", 100 * r.flip_rate, 1))

    # --- the paired contrasts that decide the prespecified criteria -------------------------------
    a = ps.loc["smilesaug_A"]
    for tag, name in [("smilesaug_D", "D"), ("smilesaug_E", "E"), ("smilesaug_G", "G")]:
        z = ps.loc[tag]
        d_auroc = z.auroc_canonical - a.auroc_canonical
        out.append((f"{name}-A canonical AUROC mean", d_auroc.mean(), 3))
        out.append((f"{name}-A canonical AUROC worst seed", d_auroc.min(), 3))
        # Criterion 4 is a ratio of mean |log-odds|, not a difference.
        out.append((f"{name}-A confidence ratio",
                    z.mean_abs_logodds.mean() / a.mean_abs_logodds.mean(), 2))
        out.append((f"{name}-A ECE", (z.ece_canonical - a.ece_canonical).mean(), 3))
        out.append((f"{name}-A Brier", (z.brier_canonical - a.brier_canonical).mean(), 3))

    # --- arm E per seed, the table the promotion rests on -----------------------------------------
    for seed in SEEDS:
        for tag, name in [("smilesaug_A", "A"), ("smilesaug_E", "E")]:
            r = ps.loc[(tag, seed)]
            out.append((f"{name} seed {seed} canonical AUROC", r.auroc_canonical, 3))
            out.append((f"{name} seed {seed} rewritten AUROC", r.auroc_rewritten, 3))
            out.append((f"{name} seed {seed} Spearman", r.spearman, 3))
            out.append((f"{name} seed {seed} flip rate", r.flip_rate, 3))
        out.append((f"A seed {seed} confident-half flips",
                    ps.loc[("smilesaug_A", seed), "flip_rate_confident_half"], 3))

    # --- matched-epoch validation deltas: the not-a-selection-artefact claim ----------------------
    base = matched_epoch_valid_auroc("smilesaug_A")
    for tag, name in [("smilesaug_D", "D"), ("smilesaug_E", "E"), ("smilesaug_G", "G")]:
        delta = matched_epoch_valid_auroc(tag) - base
        for epoch in (1, 2, 3):
            out.append((f"matched epoch {epoch} {name}-A valid AUROC", delta.loc[epoch], 3))
    d_valid = matched_epoch_valid_auroc("smilesaug_D")
    out.append(("D valid AUROC epoch 2", d_valid.loc[2], 3))
    out.append(("D valid AUROC epoch 3", d_valid.loc[3], 3))

    # --- the budget, which is the whole design ----------------------------------------------------
    pol = {}
    for tag in ARMS:
        p = f"results/jev_qlora_augpolicy_{tag}.json"
        if os.path.exists(p):
            with open(p) as fh:
                pol[tag] = {r["seed"]: r for r in (json.loads(x) for x in fh if x.strip())}
    if "smilesaug_E" in pol:
        for seed in SEEDS:
            out.append((f"items per epoch seed {seed}",
                        pol["smilesaug_E"][seed]["molecules"], 0))

    # --- realized canonical shares, and the sampling argument in section 7 ------------------------
    for tag, name in [("smilesaug_D", "D"), ("smilesaug_E", "E"), ("smilesaug_G", "G")]:
        tl = pd.read_csv(f"results/jev_qlora_trainloss_{tag}.csv")
        sh = tl.groupby(["seed", "epoch"]).canonical_share.first()
        for seed in SEEDS:
            out.append((f"{name} realized share seed {seed}", sh.loc[seed].mean(), 3))
        if name == "E":
            n = tl.groupby(["seed", "epoch"]).size()
            sd = np.sqrt(0.25 / n)
            z = (sh - 0.5) / sd
            chi = float((z ** 2).sum())
            out.append(("E share worst epoch", sh.max(), 3))
            out.append(("E share binomial sd", float(sd.iloc[0]), 3))
            out.append(("E share worst deviation in sd", float(z.abs().max()), 2))
            out.append(("E share chi-square", chi, 2))
            out.append(("E share chi-square df", float(len(z)), 0))
            out.append(("E share chi-square p", stats.chi2.sf(chi, len(z)), 2))


    return out


if __name__ == "__main__":
    sys.exit(run_check(REPORT, claims))
