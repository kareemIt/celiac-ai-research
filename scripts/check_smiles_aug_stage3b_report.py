"""Does every headline number in the stage-3 step-B report still match the tables it came from?

Reuses the verification loop in scripts/check_smiles_aug_report.py, like the pilot, stage-1,
stage-2 and step-A guards, so all five apply one matching rule.

This report's load-bearing claims are counts over 15 cells, not just means, so the counts are
recomputed too: a count is exactly the kind of number that survives a copy-paste while the table
under it changes. Criterion 2 is met at exactly 10/15, so a single drifted cell would flip the
verdict -- which is the reason this guard exists for this report in particular.

shortcut: the shared matcher searches for the formatted number as a substring, so a small integer
can "appear" inside a larger one -- 72 matched inside "720 molecules" here, which let a wrong
molecule range (51-92, mixing the test and valid folds) pass until the hit count was read by eye.
Upgrade to word-boundary matching in check_smiles_aug_report.py if a guard ever passes on a number
the report does not actually contain; that change touches all five guards, so it is not made here.

Usage: python scripts/check_smiles_aug_stage3b_report.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd  # noqa: E402

from analyse_matched_epoch import cells, verdicts  # noqa: E402
from check_smiles_aug_report import main as run_check  # noqa: E402

REPORT = "docs/smiles_aug_stage3b_2026-11-25.md"
EPOCHS = (1, 2, 3)


def claims():
    """(label, computed value, decimals) for every number the report's argument rests on."""
    out = []
    t = cells()
    g = t.groupby("epoch")

    # --- sections 1 and 2: both arms' epoch curves, at the 4 decimals the tables quote -----------
    for ep in EPOCHS:
        for label, col in (("control flip", "ctl_flip"), ("control Spearman", "ctl_spearman"),
                           ("control canonical AUROC", "ctl_auroc"),
                           ("E2 flip", "arm_flip")):
            out.append((f"epoch {ep} {label}", g[col].mean()[ep], 4))

    # --- section 1: the two prespecified counts. The verdict rests on these and nothing else ------
    out.append(("cells where E2 flip is lower", int((t.arm_flip < t.ctl_flip).sum()), 0))
    out.append(("cells where E2 Spearman is higher", int((t.arm_spearman > t.ctl_spearman).sum()), 0))

    # Endpoint counts, which carry the central "both arms decline" claim.
    for label, col in (("control", "ctl_spearman"), ("E2", "arm_spearman")):
        p = t.pivot(index="seed", columns="epoch", values=col)
        out.append((f"{label} seeds with Spearman epoch1 > epoch3",
                    int(p.apply(lambda r: r[1] > r[3], axis=1).sum()), 0))
    for label, col in (("control", "ctl_flip"), ("E2", "arm_flip")):
        p = t.pivot(index="seed", columns="epoch", values=col)
        out.append((f"{label} seeds with flip epoch1 > epoch3",
                    int(p.apply(lambda r: r[1] > r[3], axis=1).sum()), 0))

    # --- section 2: the per-epoch flip-advantage decay, 3 then 2 then 1 ---------------------------
    for ep in EPOCHS:
        e = t[t.epoch == ep]
        out.append((f"epoch {ep} cells where E2 flip lower", int((e.arm_flip < e.ctl_flip).sum()), 0))

    # --- section 3: the margin sensitivity table and the two near-tied margins --------------------
    m = t.arm_spearman - t.ctl_spearman
    for eps in (0.0, 0.005, 0.010, 0.050):
        out.append((f"Spearman higher by more than {eps}", int((m > eps).sum()), 0))
    s5 = t[(t.seed == 5) & (t.epoch == 2)].iloc[0]
    s7 = t[(t.seed == 7) & (t.epoch == 3)].iloc[0]
    out.append(("seed 5 epoch 2 Spearman margin", s5.arm_spearman - s5.ctl_spearman, 4))
    out.append(("seed 7 epoch 3 Spearman margin", s7.arm_spearman - s7.ctl_spearman, 4))

    # The control's epoch-1 per-seed flip rates, which is the claim that two seeds carry the mean.
    e1 = t[t.epoch == 1].sort_values("seed")
    for _, r in e1.iterrows():
        out.append((f"control epoch 1 flip seed {int(r.seed)}", r.ctl_flip, 3))
    out.append(("epoch 1 seeds where E2 flip lower", int((e1.arm_flip < e1.ctl_flip).sum()), 0))

    # --- section 4: the confidence ratio by epoch, and the confidence cell count ------------------
    for ep in EPOCHS:
        out.append((f"epoch {ep} confidence ratio",
                    g.arm_conf.mean()[ep] / g.ctl_conf.mean()[ep], 3))
    out.append(("cells where E2 confidence lower", int((t.arm_conf < t.ctl_conf).sum()), 0))

    # --- the gate's own headline, recomputed rather than quoted -----------------------------------
    from check_stage3b_gate import gate  # noqa: PLC0415 -- only needed here
    checks = gate("smilesaug_A2")
    out.append(("gate checks passed", sum(1 for c in checks if c[1]), 0))
    out.append(("gate checks total", len(checks), 0))

    # --- section 7: the per-cell molecule range the limitations quote -----------------------------
    pr = pd.read_csv("results/jev_qlora_preds_smilesaug_A2.csv")
    n = pr[pr.fold == "test"].groupby("seed").size()
    out.append(("smallest per-cell molecule count", int(n.min()), 0))
    out.append(("largest per-cell molecule count", int(n.max()), 0))
    return out


def self_check():
    """The report says the verdict is split. Assert that against the analysis, not against prose."""
    v = verdicts(cells())
    assert len(v) == 2, f"expected 2 criteria, got {[x[0] for x in v]}"
    assert v[0][1] is False, "criterion 1 (flip rate) is reported FAILED but now passes"
    assert v[1][1] is True, "criterion 2 (Spearman) is reported MET but now fails"


if __name__ == "__main__":
    self_check()
    sys.exit(run_check(REPORT, claims))
